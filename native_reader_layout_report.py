"""Paired accuracy and interleaved single-request timing of the echo/layout factorial."""
import json

import numpy as np
from matplotlib import pyplot as plt

from native_reader_layout import RECIPES, ROOT
from native_reader_layout_eval import MAIN
from native_reader_pointer import write_json

SEEDS=(11,29)
ARMS=("static21","full36")


def read(path):
    return json.loads(path.read_text())


def interval(differences):
    # Table i appears in both data seeds. Keep that pair intact when resampling.
    x=np.mean(differences,axis=0)
    rng=np.random.default_rng(384937)
    draws=rng.choice(x,(20000,len(x)),replace=True).mean(1)
    return {"pp":100*float(x.mean()),"ci95_pp":(100*np.quantile(draws,[.025,.975])).tolist()}


def summarize_matrix():
    audit=read(ROOT/"audit.json")
    raw={}
    scores={}
    for arm in ARMS:
        for seed in SEEDS:
            hashes={}
            for recipe in RECIPES:
                folder=ROOT/recipe/f"{arm}-{seed}"
                end=read(folder/"extended.json")
                expected=audit["streams"][str(seed)]["recipes"][recipe]
                for key,k in (("tokens","positions"),("payload_tokens","actual_input_tokens"),("prompts","examples"),("target_tokens","target_tokens")):
                    assert end[key]==expected[k],(folder,key,end[key],expected[k])
                d=read(folder/"test.json")
                name=f"{arm}/{recipe}/{seed}"
                raw[name]={}
                scores[name]={}
                for cell,value in d["cases"].items():
                    rec=np.array(value["records"])
                    assert rec.shape==(256,len(d["columns"]))
                    assert hashes.setdefault(cell,value["target_hash"])==value["target_hash"]
                    raw[name][cell]=rec
                    sums=dict(zip(d["columns"],map(int,rec.sum(0))))
                    sums["n"]=len(rec)
                    sums["copy_start"]=value["copy_start"]
                    scores[name][cell]=sums
    pairs={}
    for arm in ARMS:
        pairs[arm]={}
        for cell in scores[f"{arm}/fixed/11"]:
            groups={p:np.stack([raw[f"{arm}/{p}/{seed}"][cell][:,0] for seed in SEEDS]) for p in RECIPES}
            out={}
            for a,b in (("echo","fixed"),("both","layout"),("both","echo"),("layout","fixed")):
                diff=groups[a]-groups[b]
                out[f"{a} minus {b}"]={**interval(diff),"gain_loss_by_seed":
                    [[int((v>0).sum()),int((v<0).sum())] for v in diff]}
            out["echo_by_layout_interaction"]=interval(groups["both"]-groups["layout"]-groups["echo"]+groups["fixed"])
            pairs[arm][cell]=out
    return scores,pairs


def timing():
    all_times={}
    for seed in SEEDS:
        for hw in ("rtx4090","mi250"):
            d=read(ROOT/"speed"/f"{hw}-{seed}.json")
            cells={}
            for layout in ("fixed","scattered-order"):
                trials=[t for t in d["timing"] if t["layout"]==layout]
                ids=sorted(set(t["id"] for t in trials))
                assert len(ids)==16
                ms={}
                quality={}
                for path in ("native21","native36","normalized21","prior21","prior36"):
                    sub=[t for t in trials if t["path"]==path]
                    assert len(sub)==32
                    means=np.array([np.mean([t["ms"] for t in sub if t["id"]==i]) for i in ids])
                    ms[path]=means
                    rec=np.array(d["quality"][layout+"/"+path])
                    quality[path]={"final":int(rec[:,0].sum()),"trace":int(rec[:,1].sum()),"n":len(rec),
                                   "mean_output_tokens":float(rec[:,-1].mean())}
                rng=np.random.default_rng(35919)
                samples=rng.integers(len(ids),size=(10000,len(ids)))
                intervals={path:np.quantile(np.median((ms["prior21"]/v)[samples],axis=1),[.025,.975]).tolist()
                           for path,v in ms.items()}
                cells[layout]={path:{**quality[path],"vs_prior21_ci95":intervals[path],"ms":float(np.median(v)),
                    "vs_prior36":float(np.median(ms["prior36"]/v)),
                    "vs_native36":float(np.median(ms["native36"]/v)),
                    "vs_prior21":float(np.median(ms["prior21"]/v))} for path,v in ms.items()}
            all_times[f"{hw}/{seed}"]=cells
    return all_times


def publish(scores,pairs,times,probes,repairs):
    audit=read(ROOT/"audit.json")["streams"]
    doc=["# 已知初值輸出與版面增廣","",
         "兩個資料種子分別在 RTX 4090 與 MI250 上訓練。同一種子的兩個深度、四種配方共用暖啟動來源、題目、表、初值、指令、更新次數及每步的張量大小。21 層實體裁去中段 15 個 Reader，兩個深度分別最佳化。四種配方均為 4,608 次更新，初值由模型自由生成，每題只做一次 prefill。評估以最終數字為主，分開記錄整條軌跡、初值、第一個實際更新與停止情形。","",
         "| 配方 | 種子 11 實際輸入 token | 種子 29 實際輸入 token | 種子 11、29 的題數 |","|---|---:|---:|---:|"]
    for recipe in RECIPES:
        v=[audit[str(s)]["recipes"][recipe] for s in SEEDS]
        doc.append(f"| {recipe} | {v[0]['actual_input_tokens']:,} | {v[1]['actual_input_tokens']:,} | {v[0]['examples']:,}／{v[1]['examples']:,} |")
    doc+=["","每個種子各組實際處理的訓練位置數為 20,023,018／19,997,994。短格式的剩餘位置放在 EOS 之後，不計入 loss。初值輸出額外監督兩個 token。",
          "","## 24 輪，一半一跳一半兩跳","","每格為兩個資料種子的最終答對數，每個種子有 256 張封存新表。表格順序和欄位位置分開改動。八個可達值的相對順序定義查表地址。不可達欄位可以插入表中。反向表序整種布局在訓練階段封存。配對區間按 256 張測試表重抽，兩個資料種子固定，訓練變異需另看交叉複測。","",
          "| 深度與配方 | 標準 | 只換表序 | 各表補到 16 欄 | 只穿插欄位 | 穿插＋換序 | 穿插＋反向表序 | 真 16 狀態 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for recipe in RECIPES:
            cells=["／".join(str(scores[f"{arm}/{recipe}/{s}"][f"{m}/24/2"]["final"]) for s in SEEDS)
                   for m in (*MAIN,"true16")]
            doc.append("| "+" | ".join([arm+" "+recipe,*cells])+" |")
    doc+=["","fixed 沿用上一輪的查表課程。echo 額外輸出題目給定的初值。layout 使用變動的表長、表序與欄位位置。both 同時使用兩項變更。真 16 狀態另採十六個可達符號，其他欄維持八個可達狀態。",
          "","## 單請求延遲與部署對照","","每個權重種子在兩款硬體上複測，16 張相同表各跑兩次，交錯順序，模型已載入。下表取每題兩次平均後的中位數，單位為 ms／題。在 256 張表上另行記錄相同推理策略的正確率。normalized21 用公開的八狀態格式還原標準表格，再交給只訓 echo 的 21 層模型。prior21 使用前輪的已知初值示範，共兩次 prefill。prior36 使用前輪完整模型。後兩者遇到非標準版面也先還原，表格解析與生成時間均已計入。",
          "","| 裝置、種子 | 版面 | native21 | native36 | normalized21 | prior21 | prior36 |","|---|---|---:|---:|---:|---:|"]
    for key,layouts in times.items():
        for layout,rows in layouts.items():
            cells=[f"{rows[p]['ms']:.1f} ({rows[p]['final']}/256)" for p in ("native21","native36","normalized21","prior21","prior36")]
            doc.append("| "+" | ".join([key,layout,*cells])+" |")
    doc+=["","## 初值介入","","固定輸入程式，在第一個實際數字前提供正確初值或將初值循環平移一位，再比較模型的首步跟隨原始輸入還是被替換的數字。兩種正解逐題不同。這是對單步的診斷，主測與計時的初值均由模型生成。","",
          "[全部逐組統計、配對區間、R9700 介入及硬體計時](report.json) · [曝光與格式稽核](audit.json) · [實驗設定](design.json) · [版面與最終答案圖](accuracy.png) · [訓練後端交叉複測](REPLICATION.md)"]
    doc+=["","## 相同擾動題的逐項介入","","固定 21 層兩項合訓模型，在 R9700 上用相同的 256 張表和指令。每一欄獨立從原始穿插加亂序題出發。指定第一步是診斷參照，移除不可達項目只讀取輸入格式。","",
          "| 資料種子 | 原樣 | 指定正確初值 | 指定正確初值及第一步 | 只排序整張表 | 只移除不可達欄位 |",
          "|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        v=repairs[str(seed)]
        doc.append("| "+" | ".join([str(seed),*[str(v[k][0]) for k in ("free","echo","first","sort","compact")]])+" |")
    doc+=["","在標準版面，兩個種子的第一個指令若為兩跳，替換成另一個初值後，模型跟隨被替換值答對的題數為 "+
          "、".join(f"{probes[f'both-{seed}']['results']['fixed/shifted/2']['follows_shifted_start']}/{probes[f'both-{seed}']['results']['fixed/shifted/2']['n']}" for seed in SEEDS)+"。"]
    def finals(recipe,arm,cell):
        return "、".join(str(scores[f"{arm}/{recipe}/{s}"][cell]["final"])+"/256" for s in SEEDS)
    doc[2:2]=["只訓輸出初值的 21 層在標準版面答對 "+finals("echo","static21","fixed/24/2")+
              "。換成穿插且亂序的版面，兩項合訓的 21 層為 "+finals("both","static21","scattered-order/24/2")+
              "，兩項合訓的 36 層為 "+finals("both","full36","scattered-order/24/2")+"。數字依資料種子 11、29 排列。",""]
    prev=[read(ROOT/"previous"/f"raw21-{s}.json")["scores"]["fixed"][0] for s in SEEDS]
    doc+=["","在同樣的標準版面封存題上，前輪的 21 層權重直接生成時為 "+"、".join(f"{x}/256" for x in prev)+
          "。本輪的 fixed 對照與前輪共用暖啟動權重，但批量、實際題數、每步取樣及部分訓練後端有差異。估計初值輸出的效果時應使用本輪同期對照。"]
    (ROOT/"RESULTS.md").write_text("\n".join(doc)+"\n")
    colors={"fixed":"#646d79","echo":"#d48b2c","layout":"#8b5c91","both":"#197683"}
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    names=("Standard","Order","Padded","Scattered","Both","Reverse")
    for ax,arm,title in zip(axes,ARMS,("21 layers","36 layers")):
        for i,recipe in enumerate(RECIPES):
            vals=np.array([[scores[f"{arm}/{recipe}/{s}"][k+"/24/2"]["final"]/256*100 for k in MAIN] for s in SEEDS])
            x=np.arange(len(MAIN))+(i-1.5)*.18
            ax.bar(x,vals.mean(0),width=.17,color=colors[recipe],label=recipe)
            for v in vals:ax.scatter(x,v,s=7,color="black",zorder=3)
        ax.set(xticks=np.arange(len(MAIN)),xticklabels=names,title=title,ylim=(0,105))
        ax.tick_params(axis="x",rotation=22)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Free final-answer accuracy (%)")
    axes[1].legend(frameon=False,ncol=2,fontsize=8)
    fig.savefig(ROOT/"accuracy.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    scores,pairs=summarize_matrix()
    times=timing()
    probes={f"{recipe}-{seed}":read(ROOT/"probe"/f"{recipe}-{seed}.json")
            for recipe in ("echo","both") for seed in SEEDS}
    repairs={str(seed):{mode:np.array(items).sum(axis=0).tolist() for mode,items in
                        read(ROOT/"probe"/f"repairs-{seed}.json")["records"].items()} for seed in SEEDS}
    write_json(ROOT/"report.json",{"accuracy":scores,"paired":pairs,"serving":times,"echo_probe":probes,"joint_layout_repairs":repairs})
    publish(scores,pairs,times,probes,repairs)
