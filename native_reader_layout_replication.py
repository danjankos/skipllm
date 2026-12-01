"""Cross the two data streams with the training backends for the combined 21-layer recipe."""
import json
import numpy as np
import torch

from native_reader_layout import ROOT, TEST
from native_reader_layout_eval import generate,problem,score
from native_reader_pointer import model,write_json


def read(path):
    return json.loads(path.read_text())


def run():
    train={}
    shallow={}
    matrix={}
    common={}
    prompt,gold,start,ops,maps=problem(TEST,256,"scattered-order",24,2)
    for seed in (11,29):
        for site in ("rtx4090","mi250"):
            primary=(seed,site) in ((11,"rtx4090"),(29,"mi250"))
            base=ROOT if primary else ROOT/"cross-train"/site
            folder=base/"both"/f"static21-{seed}"
            d=read(folder/"test.json");train_info=read(folder/"extended.json")
            ref=read(ROOT/"both"/f"static21-{seed}"/"extended.json")
            assert all(train_info[k]==ref[k] for k in ("tokens","payload_tokens","target_tokens","prompts","step"))
            stats={k:np.asarray(v["records"]).sum(0).tolist() for k,v in d["cases"].items()}
            train[f"{site}/{seed}"]={"device":train_info["device"],"cases":stats}
            net=model("static21",folder/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
            verified=[]
            for i in (0,128):
                sl=slice(i,i+128)
                out=generate(net,net.s.middle(15),prompt[sl],61)
                verified.extend(score(out,True,gold[sl],start[sl],ops[sl],maps[sl]))
            common[f"{site}/{seed}"]=np.array(verified).sum(axis=0).tolist()
            matrix[site,seed]=np.array(verified)[:,0]
            del net
    for seed,site in ((11,"rtx4090"),(29,"mi250")):
        d=read(ROOT/"speed"/f"shallow-{site}-{seed}.json")
        shallow[f"{site}/{seed}"]={}
        for layout in ("fixed","scattered-order"):
            trials=[x for x in d["timing"] if x["layout"]==layout]
            ids=sorted(set(x["id"] for x in trials))
            ms={k:np.array([np.mean([x["ms"] for x in trials if x["recipe"]==k and x["id"]==i]) for i in ids])
                for k in ("fixed","echo","layout","both")}
            shallow[f"{site}/{seed}"][layout]={k:{"ms":float(np.median(v)),
                "speedup_vs_fixed":float(np.median(ms["fixed"]/v))} for k,v in ms.items()}
    diff={}
    for name,a,b in (("seed29_minus_11_on_rtx",("rtx4090",29),("rtx4090",11)),("seed29_minus_11_on_mi250",("mi250",29),("mi250",11)),
                   ("mi250_minus_rtx_seed11",("mi250",11),("rtx4090",11)),("mi250_minus_rtx_seed29",("mi250",29),("rtx4090",29))):
        v=matrix[a]-matrix[b]
        boot=np.random.default_rng(137501).choice(v,(20000,len(v))).mean(1)
        diff[name]={"pp":100*v.mean(),"ci95_pp":(100*np.quantile(boot,[.025,.975])).tolist(),
                    "gained":int((v>0).sum()),"lost":int((v<0).sum())}
    write_json(ROOT/"replication.json",{"cross_train":train,"common_inference":{"device":torch.cuda.get_device_name(),"joint":common},"matched_changes":diff,"shallow_timing":shallow})
    text=["# 21 層合訓的交叉複測","","看到兩個初始組的差距後，再交換訓練後端複測。使用同一份父權重、同一資料種子內完全相同的表、程式、更新次數與 token 預算。在兩種硬體／軟體組合上各訓兩次，每個「資料種子 × 訓練後端」組合一次。各在訓練所在地做自由生成。這個交叉可以檢查兩個已知資料流的結果能否跨設備重現。每個格子只有一次訓練。","",
          "| 訓練後端 | 資料種子 | 標準 | 只換表序 | 補滿欄位 | 穿插欄位 | 穿插＋換序 | 未見反序 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in train.items():
        site,seed=k.split("/")
        text.append("| "+" | ".join([site,seed,*[str(v["cases"][x+"/24/2"][0])+"/256" for x in
                    ("fixed","order","pad16","scattered","scattered-order","reverse-scattered-order")]])+" |")
    text+=["","使用同一張 "+torch.cuda.get_device_name()+" 重評穿插加換序條件，依上述表格順序分別為 "+
           "、".join(str(v[0])+"/256" for v in common.values())+"。配對區間採用這次共同後端的逐圖結果。"]
    text+=["","## 同深度的計時對照","","測相同的 16 道 24 輪題，每題兩次，次序交錯。單位 ms／題。固定版面模型遇到穿插亂序時先用八狀態規格還原輸入，計時包含解析。","",
           "| 裝置與種子 | 版面 | fixed | echo | layout | both |","|---|---|---:|---:|---:|---:|"]
    for k,v in shallow.items():
        for layout,row in v.items():
            text.append("| "+" | ".join([k,layout,*[f"{row[x]['ms']:.1f}" for x in ("fixed","echo","layout","both")]])+" |")
    text+=["","[完整交叉複測與配對區間](replication.json)"]
    (ROOT/"REPLICATION.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    run()
