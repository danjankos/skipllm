"""Aggregate first-state interventions and paired single-request timing on the same maps."""
import json
from collections import defaultdict

import numpy as np

from native_reader_pointer import write_json
from native_reader_pointer_curriculum import ROOT


def read(path):
    return json.loads(path.read_text())


def paired_timing(trials):
    times=defaultdict(lambda:defaultdict(list))
    for t in trials:
        times[t["path"]][t["id"]].append(t["ms"])
    base=times["full36"]
    result={}
    for path,cases in times.items():
        ids=sorted(base)
        assert sorted(cases)==ids and all(len(cases[i])==2 for i in ids)
        avg=np.array([np.mean(cases[i]) for i in ids])
        ratio=np.array([np.mean(base[i]) for i in ids])/avg
        rng=np.random.default_rng(353003)
        boot=np.median(rng.choice(ratio,size=(10000,len(ids)),replace=True),axis=1)
        result[path]={"median_ms":float(np.median(avg)),"speedup":float(np.median(ratio)),
                      "map_ci95":np.quantile(boot,[.025,.975]).tolist(),
                      "unique_questions":len(ids),"repeats":2}
    return result


def run():
    p=ROOT/"transfer"
    rows={}
    timings={}
    details={}
    for seed in (11,29):
        both=read(p/f"handoff-rtx4090-{seed}.json")["cases"]
        single=read(p/f"initializer-rtx4090-{seed}.json")["cases"]
        raw=read(p/f"start-static21-{seed}.json")
        for k in single:
            items={path:both[k+"/"+path] for path in ("full36","static21","self-cut","handoff")}
            items["given-first"]=raw[k]["given_first"]
            items["known-start"]=single[k]
            rows[f"{seed}/{k}"]={key:{"final":v["final"],"trace":v["all_states"]} for key,v in items.items()}
            free=raw[k]["free"]
            subsequent=np.array(free["slots"])[1:]
            details[f"{seed}/{k}"]={"first":free["slots"][0],"subsequent_present":int(subsequent[:,0].sum()),
                                   "subsequent_local_correct":int(subsequent[:,2].sum())}
        for hw in ("rtx4090","mi250"):
            for group in ("handoff","initializer"):
                trials=read(p/f"{group}-{hw}-{seed}.json")["timing"]
                timings[f"{group}/{hw}/{seed}"]=paired_timing(trials)
    write_json(p/"handoff-summary.json",{"scores":rows,"timings":timings,"local_transitions":details})
    text=["# 第一個狀態與後續推理","",
          "兩個資料種子各測同一批 128 張新表。每個程式一半是一跳，另一半是兩跳或五跳。表格顯示最終數字答對數。正確第一步是診斷介入。36→21 使用獨立訓練的兩份權重，36 層自由生成分隔符及第一個數字，21 層重新 prefill 全提示和這兩個 token。自身截短則全程使用 36 層權重，在兩個 token 後直接跳過中段 15 層並復用自己的 KV。","",
          "單一 21 層初始化只用題目已知的初值 s 和表 A。先在同一張表找到 u 使 A(u)=s，以這個等式構成輔助題的第一個示範。模型自行生成輔助題的下一個狀態，即原題的首次轉移，再用同一模型重新 prefill 原題並繼續。這個控制利用轉移表可逆、初值明示的任務結構。它不讀取任何原題的標準輸出。","",
          "| 種子 | 更新數 | 難步跳數 | 固定 36 | 固定 21 | 21 給正確第一步 | 36 自身截短 | 36→獨立 21 | 已知初值、全 21 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in (11,29):
        for h in (2,5):
            for rounds in (8,24,48):
                rec=rows[f"{seed}/{rounds}/{h}"]
                text.append("| "+" | ".join(map(str,[seed,rounds,h]+[rec[k]["final"] for k in ("full36","static21","given-first","self-cut","handoff","known-start")]))+" |")
    text+=["","## 單請求端到端時間","","在 24 輪一／兩跳任務上，16 道相同題各跑兩次，順序逐題交錯。包含 prefill、全部自由生成、主機同步、路徑切換與初始化輔助題的建構。模型已載入，兩份模型交接時都在裝置上。報告各題兩次均值的中位數，加速比是同題相對完整 36 層的比值中位數。","","| 裝置、種子 | 配置 | ms／題 | 相對完整 36 層 |","|---|---|---:|---:|"]
    for hw in ("rtx4090","mi250"):
        for seed in (11,29):
            for path,rec in timings[f"initializer/{hw}/{seed}"].items():
                text.append(f"| {hw} · {seed} | {path} | {rec['median_ms']:.1f} | {rec['speedup']:.3f}× |")
    text+=["","[逐項配對統計、整條軌跡與後續轉移](handoff-summary.json)"]
    (p/"HANDOFF.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    run()
