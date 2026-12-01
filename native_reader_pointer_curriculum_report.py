"""Summarize free answers and first-state comparisons, paired by held-out map."""
import json
import math

import numpy as np

from native_reader_pointer import make_batch, write_json
from native_reader_pointer_curriculum import ROOT, TEST_SPLIT

ARMS=("static21","full36")
SEEDS=(11,29)
MIXED=("8/light","8/heavy","24/light","24/heavy")


def read(path):
    return json.loads(path.read_text())


def paired(a,b):
    # Input is (data seed, program condition, table). Repeated observations on
    # one table stay together throughout resampling.
    diff=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    per_map=diff.mean(axis=(0,1))
    draws=np.random.default_rng(198191).choice(per_map,(20000,len(per_map))).mean(axis=1)
    return {"pp":100*float(per_map.mean()),"ci95_pp":(100*np.quantile(draws,[.025,.975])).tolist(),
            "gain_loss_by_seed":[[int((s>0).sum()),int((s<0).sum())] for s in diff]}


def wilson_lower(k,n):
    z=1.959964
    p=k/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def report():
    rows={}
    first={}
    free={}
    curves={}
    history={}
    hints={}
    for recipe in ("original","curriculum","cut36"):
        for arm in (("full36",) if recipe=="cut36" else ARMS):
            tag=f"{recipe}/{arm}"
            first[tag]=[]
            free[tag]=[]
            for seed in SEEDS:
                key=f"{tag}-{seed}"
                folder=ROOT/"eval"/recipe/f"{arm}-{seed}"
                result=read(folder/"test-4608.json")
                digits=result["first_digits"]
                vals=[sum(digits[f"table-{h}"]) for h in range(1,6)]
                chains=[sum(digits[f"chain-{h}"]) for h in range(1,6)]
                first[tag].append([digits[f"chain-{h}"] for h in range(1,6)])
                mat=[[int(item["correct"]) for item in result["cells"][k]["items"]] for k in MIXED]
                free[tag].append(mat)
                metrics=[result["cells"][k]["metrics"] for k in MIXED]
                rows[key]={"named":vals,"chain":chains,"mixed_final":int(np.sum(mat)),
                           "mixed_trace":sum(m["exact_trace"] for m in metrics),
                           "mixed_n":sum(m["count"] for m in metrics),
                           "mixed_has_final":sum(m["has_final"] for m in metrics),
                           "cells":{k:v["metrics"]["final"] for k,v in result["cells"].items()}}
                if recipe=="curriculum":
                    hs=read(folder/"hints.json")["first_chain"]
                    hints[key]={k:{m:sum(v) for m,v in stats.items()} for k,stats in hs.items()}
                    curves[key]={}
                    for step in (768,1536,3072,4608):
                        dv=read(folder/f"dev-{step}.json")["first_digits"]
                        curves[key][step]={"named":[sum(dv[f"table-{h}"]) for h in range(1,6)],
                                           "chain":[sum(dv[f"chain-{h}"]) for h in range(1,6)]}
                history[key]=[[item["id"] for item in result["cells"][k]["items"]] for k in MIXED]
    ids=next(iter(history.values()))
    assert all(v==ids for v in history.values())
    deltas={}
    for a,b in (("curriculum/static21","original/static21"),("curriculum/full36","original/full36"),
                ("curriculum/full36","curriculum/static21"),("curriculum/full36","cut36/full36")):
        deltas[f"{a} minus {b}"]={"mixed_final":paired(free[a],free[b]),
                                "first":{str(k):paired(np.asarray(first[a])[:,k-1:k],np.asarray(first[b])[:,k-1:k]) for k in (1,2,3,5)}}
    expansion={}
    for arm in ARMS:
        acc=[rows[f"curriculum/{arm}-{s}"]["chain"][1] for s in SEEDS]
        lower=[wilson_lower(k,256) for k in acc]
        expansion[arm]={"first_two_hop":acc,"wilson_lower":lower,"both_above_chance":min(lower)>.125}
    ret={}
    for cell in MIXED:
        rounds,density=cell.split("/")
        _,_,states,_,_,start=make_batch(TEST_SPLIT,0,256,int(rounds),density)
        ret[cell]=int((start==states[:,-1]).sum())
    write_json(ROOT/"report.json",{"rows":rows,"paired":deltas,"matched_hints":hints,"development":curves,
                                   "expansion_gate":expansion,"return_start":ret})


def publish():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    r=read(ROOT/"report.json")
    a=read(ROOT/"audit.json")["streams"]
    rows=r["rows"]
    txt=["# 固定 token 預算下的查表與組合課程","","完整 36 層的兩個資料種子在首次無提示兩跳都答對 256/256，首次三跳和五跳仍接近猜測。專門訓練的 21 層在首次兩跳僅得 29/256 與 23/256；但在 8 狀態、24 輪一／兩跳測試，只用已知初值設計一個可驗證的示範，同一個 21 層模型就分別有 128/128、126/128 整條軌跡正確。詳見第一步介入與實測延遲。","",
         "五張新表各列出八個狀態的去向。一次兩跳從同一個輸入起點先查 A，再用得到的狀態查 B。無提示題要求模型直接輸出結果。舊配方的一跳只查 A。新配方先以同一種指令分別查 A–E，之後的鏈式指令可以要求模型在答案中寫出中間狀態，逐階段減少這些提示。最後 512 步的鏈式程式一律無提示。",
         "","兩種配方沿用同一份暖啟動權重、相同最佳化器排程與 4,608 步。每個種子和每種深度都見過 221,184 張相同的訓練表，初始狀態、序列長度與監督位置數也逐步匹配。兩個資料種子各有 "+f"{a['11']['totals']['input_tokens']:,} 與 {a['29']['totals']['input_tokens']:,} 個輸入 token。"
         +"測試使用 256 張新表，四個混合條件分別為 8／24 次狀態更新與 25%／75% 五跳。兩個訓練種子共用測試表。區間按表配對重抽，涵蓋測試表的變異。",
         "","## 封存測試","",
         "| 配方、層數、資料種子 | A–E 直接查找，各 /256 | 首次無提示 1／2／3／5 跳，各 /256 | 混合程式最終答案 /1,024 | 整條軌跡 /1,024 |","|---|---|---|---:|---:|"]
    for recipe,arm in ((s,a) for s in ("original","curriculum","cut36") for a in (("full36",) if s=="cut36" else ARMS)):
        for seed in SEEDS:
            v=rows[f"{recipe}/{arm}-{seed}"]
            txt.append("| "+" | ".join([f"{recipe} · {arm} · {seed}","／".join(map(str,v["named"])),
                     "／".join(str(v["chain"][j]) for j in (0,1,2,4)),str(v["mixed_final"]),str(v["mixed_trace"])])+" |")
    txt+=["","cut36 在已按完整 36 層訓練的權重上跳過中段 15 層。所有模型在主測都用無提示的原始鏈式程式自由生成。首次狀態測試提供第一個分隔符，當下尚未出現任何狀態值。混合程式若直接回傳初值，可答對 "+str(sum(r["return_start"].values()))+"/1,024。",
          "","## 對同一個邏輯步驟提供中間位置","",
          "三組題開頭分別要求直接給出鏈式結果、用 H 指令逐個輸出中間狀態、用具名單表指令按次序走完各步。下表比較最末一個狀態。自由生成時中間數字全部由模型自己產生。","",
          "| 深度、資料種子 | 邏輯跳數 | 直接自由生成 | H 逐步自由生成 | 具名逐步自由生成 | H 介入，提供正確中間數字 |",
          "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for seed in SEEDS:
            h=r["matched_hints"][f"curriculum/{arm}-{seed}"]
            for depth in (2,3,5):
                txt.append(f"| {arm} · {seed} | {depth} | {h[f'{depth}/unhinted']['free_last']}/256 | {h[f'{depth}/hinted']['free_last']}/256 | {h[f'{depth}/named']['free_last']}/256 | {h[f'{depth}/hinted']['gold_intermediates']}/256 |")
    passed=any(v["both_above_chance"] for v in r["expansion_gate"].values())
    if passed:
        stats={}
        for arm in ARMS:
            for seed in SEEDS:
                d=read(ROOT/"transfer"/f"{arm}-{seed}.json")
                stats[f"{arm}-{seed}"]={"first":{k:[sum(v[str(h)]) for h in range(1,6)] for k,v in d["first_digits"].items()},
                                       "cases":{k:np.array(v).sum(axis=0).tolist() for k,v in d["cases"].items()}}
        write_json(ROOT/"transfer"/"summary.json",stats)
        txt+=["","## 擴大狀態空間與輸出長度","","零追加訓練，以 128 張新表分別測 8／24／48 次更新。每題一半是一跳，另一半是兩跳或五跳。16 狀態使用 0–9、a–f 的單 token 符號；這同時改變了表長與答案符號。padded8 保留原八狀態和全部真值，在每張表後加八個不可達項目，可單獨量出改變表排列版面的影響。","",
              "| 深度、種子 | 表格 | 混合一／兩跳，8 輪 | 24 輪 | 48 輪 | 48 輪全軌跡 |","|---|---|---:|---:|---:|---:|"]
        for model,ss in stats.items():
            for layout in ("8","padded8","16"):
                c=ss["cases"]
                txt.append(f"| {model} | {layout} | {c[f'{layout}/8/2'][0]}/128 | {c[f'{layout}/24/2'][0]}/128 | {c[f'{layout}/48/2'][0]}/128 | {c[f'{layout}/48/2'][1]}/128 |")
        txt+=["","[全部條件與停止率](transfer/summary.json)"]
    txt+=["","[配對統計與信賴區間](report.json) · [訓練資料稽核](audit.json) · [預先固定的評估條件](design.json) · [無提示學習曲線](first-state.png) · [第一步介入與實測延遲](transfer/HANDOFF.md)"]
    (ROOT/"RESULTS.md").write_text("\n".join(txt)+"\n")
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout="constrained")
    for axis,metric,title in zip(ax,("named","chain"),("Named single-table reads","First unhinted two-hop state")):
        for arm,col in (("static21","#25738c"),("full36","#aa4b2b")):
            for seed,style in ((11,"o-"),(29,"s--")):
                curve=r["development"][f"curriculum/{arm}-{seed}"]
                xx=sorted(map(int,curve))
                yy=[np.mean(curve[str(x)]["named"]) if metric=="named" else curve[str(x)]["chain"][1] for x in xx]
                axis.plot(xx,np.array(yy)*100/128,style,color=col,label=f"{arm} / {seed}",ms=4)
        axis.axhline(12.5,lw=.8,ls=":",color="gray")
        axis.set(xlabel="Training updates",title=title,ylim=(0,104))
        axis.spines[["top","right"]].set_visible(False)
    ax[0].set_ylabel("Correct on development maps (%)")
    ax[0].legend(fontsize=8,frameon=False)
    fig.savefig(ROOT/"first-state.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    report()
    publish()
