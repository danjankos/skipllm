"""Pair final answers and estimated speed under registered oracle quotas."""
import argparse
import csv
import hashlib
import json

import numpy as np

from native_reader_dense_data import RUN, dump
from native_reader_data import RUN as BASE

KINDS=("arithmetic","tracking","passkey-16","passkey-128","passkey-512")


def load(path):
    return json.loads(path.read_text())


def paired(base,case):
    ref=np.array([r["correct"] for r in base["outputs"]],dtype=int)
    cur=np.array([r["correct"] for r in case["outputs"]],dtype=int)
    diff=cur-ref
    rng=np.random.default_rng(80244)
    ci=np.quantile(rng.choice(diff,(10000,len(ref))).mean(1),[.025,.975])
    return {"full_correct":int(ref.sum()),"correct":int(cur.sum()),
            "gained":int((diff>0).sum()),"lost":int((diff<0).sum()),
            "agreement":sum(a["value"] is not None and a["value"]==b["value"] for a,b in zip(base["outputs"],case["outputs"])),
            "delta_interval_pp":(100*ci).tolist() if diff.any() else None}


def summarize(step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=RUN/"oracle"/f"elastic-{step}"
    speed=load(BASE/"report.json")["timing"]
    out={"step":step,"arch":{},"curves":{},"milestones":{},"text_path_curve":{}}
    for arm in ("dense","shared","elastic"):
        out["arch"][arm]={}
        for group in ("dev","fresh"):
            vals=load(RUN/arm/f"eval-{step}-{group}.json")
            out["arch"][arm][group]={k:{"bpb":v["bpb"],"counts":{kind:v["tasks"][kind]["correct"] for kind in KINDS}} for k,v in vals.items()}
        out["text_path_curve"][arm]={}
        for f in sorted((RUN/arm).glob("text-*.json")):
            v=load(f)
            out["text_path_curve"][arm][f.stem.split("-")[1]]={"full":v["0"],"delta11":v["11"]-v["0"],"delta15":v["15"]-v["0"]}
        out["milestones"][arm]={}
        for f in sorted((RUN/arm).glob("eval-*-dev.json")):
            n=f.name.split("-")[1]
            out["milestones"][arm][n]={task:v["correct"] for task,v in load(f)["0"]["tasks"].items()}
    if step>5120:
        out["paired_dev_change_since_primary"]={}
        for arm in ("dense","shared","elastic"):
            before=load(RUN/arm/"eval-5120-dev.json")["0"]["tasks"]
            after=load(RUN/arm/f"eval-{step}-dev.json")["0"]["tasks"]
            out["paired_dev_change_since_primary"][arm]={kind:paired(before[kind],after[kind]) for kind in KINDS}
    out["fixed_path_pairs"]={}
    full_models={arm:load(RUN/arm/f"eval-{step}-fresh.json") for arm in ("dense","shared","elastic")}
    for arm,paths in full_models.items():
        for k,entry in paths.items():
            for kind in KINDS:
                case=entry["tasks"][kind]
                out["fixed_path_pairs"][f"{arm}/{k}/{kind}"]={
                    "relative_dense":paired(full_models["dense"]["0"]["tasks"][kind],case),
                    "relative_own_full":paired(paths["0"]["tasks"][kind],case)}
    design=load(RUN/("oracle-replication-design.json" if step>5120 and (RUN/"oracle-replication-design.json").exists() else "oracle-design.json"))
    pts=design["p"]
    rows=[]
    per_item=[]
    for k in (11,15):
        for task in KINDS:
            canon=load(root/f"{task}-{k}-canonical.json")
            exact=load(root/f"{task}-{k}-exact.json")
            for method in ("loss","entropy"):
                curves=load(root/f"{task}-{k}-{method}.json")
                full=curves["0"]
                key=f"{task}/{k}/{method}"
                out["curves"][key]={}
                for p in pts:
                    point=curves[str(p)]
                    for i,(ref,pred,item) in enumerate(zip(full["outputs"],point["outputs"],design["fresh"][task],strict=True)):
                        per_item.append({"task":task,"index":i,"prompt_sha256":hashlib.sha256(item["prompt"].encode()).hexdigest(),
                                         "skip":k,"policy":method,"quota":p,"expected":int(item["answer"]),
                                         "full_answer":ref["value"],"routed_answer":pred["value"],
                                         "correct":pred["correct"],"paired_change":int(pred["correct"])-int(ref["correct"]),
                                         "short_slots":pred["short"],"total_slots":pred["steps"]})
                    counts=point["counts"]
                    val=paired(full,point)
                    val["quota"]=p
                    val["realized"]=q=counts["short"]/counts["live"]
                    val["numeric_short_fraction"]=counts.get("short_numeric_slots",0)/max(1,counts["numeric_slots"])
                    first=counts["first_slots"]
                    later=counts["live"]-first
                    later_short=counts["short"]-counts.get("short_first_slots",0)
                    val["postprefill_short_fraction"]=later_short/max(1,later)
                    val["short_first_changes_token"]=counts.get("short_first_changes_token",0)
                    length={"arithmetic":20,"tracking":44,"passkey-16":56,"passkey-128":238,"passkey-512":850}[task]
                    for w in ("4096","5120"):
                        bench=RUN/f"numeric-width-{w}.json"
                        if bench.exists() and not val["short_first_changes_token"]:
                            measured=load(bench)["ms"][str(length)]
                            prefill=first*measured["prefill_ms"]
                            full_decode=(full["counts"]["live"]-first)*measured["decode_ms_0"]
                            routed_decode=(later-later_short)*measured["decode_ms_0"]+later_short*measured[f"decode_ms_{k}"]
                            val["estimated_full_prefill_to_stop_mi250_"+w]=(prefill+full_decode)/(prefill+routed_decode)
                    val["canonical_best_correct"]=canon["max_correct"][str(p)]
                    val["exact_numeric_best_correct"]=exact["frontier"][str(p)]["max_correct"]
                    val["exact_numeric_retained"]=exact["frontier"][str(p)]["retained_full_correct"]
                    val["exact_numeric_slots"]=exact["frontier"][str(p)]["total_generated_slots"]
                    val["exact_b1_full_correct"]=exact["full_correct"]
                    for w in ("4096","5120"):
                        latency=speed[w]["2048"]["median_ms"]
                        val["ideal_speed_"+w]=latency["0"]/((1-q)*latency["0"]+q*latency[str(k)])
                        val["estimated_postprefill_decode_to_stop_"+w]=(full["counts"]["live"]-first)*latency["0"]/((later-later_short)*latency["0"]+later_short*latency[str(k)])
                        val["estimated_decode_to_stop_"+w]=val["ideal_speed_"+w]*full["counts"]["live"]/counts["live"]
                        best=exact["frontier"][str(p)]
                        spend=(best["total_generated_slots"]-best["short_slots"])*latency["0"]+best["short_slots"]*latency[str(k)]
                        val["exact_estimated_decode_to_stop_"+w]=exact["full_slots"]*latency["0"]/spend
                    rows.append({"task":task,"skip":k,"method":method,**val})
                    out["curves"][key][str(p)]=val
                assert set(curves)==set(map(str,pts))
    dump(RUN/"report.json",out)
    with (RUN/"oracle-paired.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader();writer.writerows(rows)
    with (RUN/"oracle-items.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(per_item[0]))
        writer.writeheader();writer.writerows(per_item)
    lowest=min(min(x["correct"],x["exact_numeric_best_correct"]) for curve in out["curves"].values() for x in curve.values())
    ymin=max(0,min(90,5*int((100*lowest/96-3)//5)))
    fig,axes=plt.subplots(2,5,figsize=(16,6),layout="constrained",sharex=True,sharey=True)
    for r,k in enumerate((11,15)):
        for j,task in enumerate(KINDS):
            ax=axes[r,j]
            for method,color,label in (("loss","#126c91","Gold loss"),("entropy","#b75c2b","Shallow entropy")):
                curve=out["curves"][f"{task}/{k}/{method}"]
                ax.plot([100*p for p in pts],[100*curve[str(p)]["correct"]/96 for p in pts],".-",color=color,label=label)
            curve=out["curves"][f"{task}/{k}/loss"]
            ax.plot([100*p for p in pts],[100*curve[str(p)]["exact_numeric_best_correct"]/96 for p in pts],":",color="#555",label="Exact numeric oracle (B1)")
            ax.axvline(60 if k==11 else 45,ls="--",lw=.8,color="#888")
            ax.set(xlim=(0,100),ylim=(ymin,102),title=(task if r==0 else None))
            if r==1:ax.set_xlabel("Short tokens (%)")
            if j==0:ax.set_ylabel(f"Skip {k}: correct (%)")
            ax.grid(axis="y",alpha=.2)
    axes[1,0].legend(frameon=False,fontsize=8,loc="lower left")
    fig.suptitle("Free-generated final answers on fresh prompts (96 per task)")
    temporary=RUN/"oracle-accuracy.partial.png"
    fig.savefig(temporary,dpi=160)
    plt.close(fig)
    temporary.replace(RUN/"oracle-accuracy.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("step",type=int,default=5120,nargs="?")
    summarize(p.parse_args().step)
