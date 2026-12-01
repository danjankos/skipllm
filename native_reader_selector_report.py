"""Summarize paired final answers, task-specific routing and measured request times."""
import csv
import hashlib
import json
import random
from collections import Counter
import math
import statistics

import numpy as np
from tokenizers import Tokenizer

from native_reader_data import RUN as BASE
from native_reader_dense_data import dump
from native_reader_selector import ARMS,ROOT,TASKS,items,read


def track_dependencies(row):
    prompt=row["prompt"]
    program, query=prompt.removeprefix("Track: ").split(". Read ")
    name=query.split(".")[0]
    count=0
    for op in reversed(program.split("; ")[3:]):
        if op.startswith("swap "):
            a,b=op[5:].split(",")
            if name in (a,b):
                name=b if name==a else a
                count+=1
        else:
            dest,src=op.split("=")
            if name==dest:
                name=src
                count+=1
    return count


def compare(base,rows):
    gained=sum(x["correct"] and not b["correct"] for b,x in zip(base,rows,strict=True))
    lost=sum(b["correct"] and not x["correct"] for b,x in zip(base,rows))
    discord=gained+lost
    pvalue=min(1.,2*sum(math.comb(discord,i) for i in range(min(gained,lost)+1))/(2**discord))
    return {"gained":gained,"lost":lost,"mcnemar_two_sided":pvalue,"agreement":sum(b["value"] is not None and b["value"]==x["value"] for b,x in zip(base,rows))}


def stats(base,rows,tok):
    digit=[]
    routes=[]
    for x in rows:
        routes.extend(x["short"])
        digit.extend(h for h,t in zip(x["short"],x["tokens"]) if tok.id_to_token(t).isdigit())
    return {"n":len(rows),"correct":sum(x["correct"] for x in rows),**compare(base,rows),"short":sum(routes),
            "slots":len(routes),"rate":sum(routes)/len(routes),"digit_short":sum(digit),"digit_slots":len(digit),
            "ended":sum(x["eos"] for x in rows)}


def latency(arm,site,folder=ROOT):
    by_task={}
    joint=[]
    for task in TASKS:
        file=folder/f"latency-{arm}-{site}-{task}.json"
        if not file.exists():return None
        rows=read(file)["records"]
        assert len(rows)==24
        paired=[]
        for x in rows:
            paired.append([statistics.median(rep[k] for rep in x["repeat_ms"]) for k in ("full","short","online","replay","original")])
        by_task[task]=paired
        joint+=paired
    out={}
    for task,rows in [*by_task.items(),("all",joint)]:
        v=np.array(rows)
        b=np.random.default_rng(9473).integers(0,len(v),size=(5000,len(v)))
        boots=v[b].sum(1)
        out[task]={"n":len(v),"mean_ms":dict(zip(("full","short","online","replay","original"),v.mean(0).tolist())),
                   "online_speedup":v[:,0].sum()/v[:,2].sum(),"static_speedup":v[:,0].sum()/v[:,1].sum(),
                   "paired_95":np.quantile(boots[:,0]/boots[:,2],[.025,.975]).tolist()}
    return out


def schedule_exposure():
    pilot=read(BASE/"design.json")
    config=read(ROOT.parent/"data.json")
    stages=[("pilot",pilot["steps"],pilot["batch"]*pilot["seq"],pilot["train_skip_lengths"],0,0),
            ("primary",5120,98304,config["skip_choices"],0,0),
            ("extension",640,49152,config["skip_choices"],5120,0)]
    for arm in ARMS:
        cfg=read(ROOT/arm/"data.json")
        stages.append((arm,cfg["steps"],cfg["batch"]*cfg["seq"],cfg["skip_choices"],5760,cfg["promote_short_probability"]))
    out={}
    for stage,steps,tokens,choices,parent,promote in stages:
        gen=random.Random(pilot["drop_seed"])
        hist=Counter()
        middle=np.zeros(15,dtype=int)
        samples={}
        for i in range(steps):
            if stage!="pilot":
                gen=random.Random(67381+parent+i)
            k=gen.choice(choices)
            start=gen.randrange(16-k) if k else 0
            if promote and random.Random(964931+i).random()<promote:
                k=0
            samples[i+1]=k
            hist[k]+=1
            middle+=1
            middle[start:start+k]-=1
        if stage=="pilot":
            assert {int(k):v for k,v in read(BASE/"elastic-12891"/"training.json")["skip_length_batches"].items()}==dict(hist)
        else:
            folder=ROOT.parent if stage=="primary" else ROOT.parent/"extension1" if stage=="extension" else ROOT/stage
            for line in (folder/"elastic"/"log.jsonl").read_text().splitlines():
                event=json.loads(line)
                if event["step"]<=steps:
                    assert samples[event["step"]]==event["k"]
        out[stage]={"steps":steps,"tokens_per_step":tokens,"histogram":dict(hist),"middle_executions":middle.tolist(),
                    "full_fraction":hist[0]/steps,"active_layers":36-sum(k*v for k,v in hist.items())/steps}
    return out


def main(confirmation=False):
    folder=ROOT/"confirmation" if confirmation else ROOT
    split="confirm" if confirmation else "test"
    winner=read(ROOT/("follow-winner.json" if confirmation else "winner.json"))["arm"]
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    arms=["initial",*ARMS,"shared"]
    if (ROOT/"static-middle-only-tracking.json").exists():arms.append("middle-only")
    if confirmation:
        arms=["initial","middle-only","middle-continued","middle-tracking","shared"]
        if (folder/"static-full-only-tracking.json").exists():arms.append("full-only")
        if (folder/"static-usual-tracking.json").exists():arms.append("usual")
    out={"exposure":schedule_exposure(),"winner":None if confirmation and not read(ROOT/"follow-winner.json")["eligible"] else winner,"tasks":{},"tracking_by_dependencies":{},"latency":{},"shapes":{}}
    lines=[]
    for arm in arms:
        out["tasks"][arm]={}
        all_routes={}
        for task in TASKS:
            group=items(split,task);s=read(folder/f"static-{arm}-{task}.json")
            file=folder/f"online-{arm}-{task}.json"
            if file.exists():s.update(read(file))
            out["tasks"][arm][task]={}
            for policy,rows in s.items():
                assert len(rows)==len(group)
                summary=stats(s["full"],rows,tok)
                if policy=="online":
                    summary.update(versus_short=compare(s["short"],rows),versus_matched=compare(s["matched"],rows))
                out["tasks"][arm][task][policy]=summary
                all_routes.setdefault(policy,[]).extend(rows)
                if task=="tracking":
                    tab=out["tracking_by_dependencies"].setdefault(arm,{}).setdefault(policy,{})
                    for n in range(4):
                        ix=[i for i,r in enumerate(group) if track_dependencies(r)==n]
                        tab[str(n)]={"n":len(ix),"correct":sum(rows[i]["correct"] for i in ix)}
                for i,(r,p,b) in enumerate(zip(group,rows,s["full"])):
                    lines.append((arm,task,i,hashlib.sha256(r["prompt"].encode()).hexdigest(),policy,int(r["answer"]),b["value"],
                                  p["value"],p["correct"],int(p["correct"])-int(b["correct"]),''.join(str(int(t)) for t in p["short"])))
        out["tasks"][arm]["all"]={}
        for policy,rows in all_routes.items():
            z=stats(all_routes["full"],rows,tok)
            if policy=="online":z.update(versus_short=compare(all_routes["short"],rows),versus_matched=compare(all_routes["matched"],rows))
            out["tasks"][arm]["all"][policy]=z
        for site in ("dd","amd"):
            timing=latency(arm,site,folder)
            if timing:out["latency"][f"{site}/{arm}"]=timing
    for site in ("dd","amd"):
        for width in (4096,5120):
            f=ROOT/f"shape-{site}-{width}.json"
            if f.exists():out["shapes"][f"{site}/{width}"]=read(f)
    dev=read(BASE/"eval.json")["tasks"]
    out["thirds_dev"]={}
    for f in ROOT.glob("thirds-*.json"):
        out["thirds_dev"][f.stem.removeprefix("thirds-")]={
            mask:{task:sum(v==int(r["answer"]) for v,r in zip(vals,dev[task],strict=True))
                  for task,vals in tasks.items()} for mask,tasks in read(f).items()}
    out["matched_tracking_seeds"]={}
    for f in folder.glob("matched-seeds-*.json"):
        a=f.stem.removeprefix("matched-seeds-")
        matrix=np.array(read(f)["predicted"],dtype=object)
        chosen=read(folder/f"online-{a}-tracking.json")
        assert matrix[:,0].tolist()==[row["value"] for row in chosen["matched"]]
        target=np.array([int(row["answer"]) for row in items(split,"tracking")])
        hits=(matrix==target[:,None])
        scores=hits.sum(0)
        policy=np.array([row["correct"] for row in chosen["online"]])
        diff=policy-hits.mean(1)
        rng=np.random.default_rng(29041)
        draws=rng.choice(diff,size=(8192,len(diff))).mean(1)
        out["matched_tracking_seeds"][a]={"runs":len(scores),"mean":float(scores.mean()),"min":int(scores.min()),
                    "max":int(scores.max()),"online":int(policy.sum()),"online_minus_mean_pp":float(100*diff.mean()),
                    "question_bootstrap_95_pp":(100*np.quantile(draws,[.025,.975])).tolist()}
    out["c4_bpb"]={a:read(ROOT/f"c4-{a}.json") for a in arms if (ROOT/f"c4-{a}.json").exists()}
    if confirmation and (folder/"static-usual-tracking.json").exists():
        out["online_vs_best_static"]={}
        total_static,total_online=[],[]
        for t in TASKS:
            static=read(folder/f"static-usual-{t}.json")["short"]
            online=read(folder/f"online-full-only-{t}.json")["online"]
            total_static.extend(static)
            total_online.extend(online)
            out["online_vs_best_static"][t]=compare(static,online)
        out["online_vs_best_static"]["all"]=compare(total_static,total_online)
        out["cross_latency"]={}
        for site in ("dd","amd"):
            fs=[folder/f"cross-latency-{site}-{t}.json" for t in TASKS]
            if all(f.exists() for f in fs):
                series=[row for f in fs for row in read(f)]
                means={key:float(np.mean([statistics.median(rep[key] for rep in row) for row in series])) for key in ("static","online")}
                out["cross_latency"][site]={"mean_request_ms":means,"online_over_static_time":means["online"]/means["static"]}
    dump(folder/"report.json",out)
    draw(out,arms,folder)
    with (folder/"paired-answers.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(("arm","task","index","prompt_sha256","policy","expected","full","predicted","correct","change","short_mask"))
        writer.writerows(lines)


def draw(report,arms,folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names={"initial":"Original elastic","usual":"32% full","two-thirds":"66% full",
           "full-only":"100% full","middle-only":"Train middle only","middle-continued":"Middle, original loss","middle-tracking":"Middle, tracking loss","shared":"Fixed shared"}
    order=[a for a in ("initial","usual","two-thirds","full-only","middle-only","middle-continued","middle-tracking","shared") if a in arms]
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    y=np.arange(len(order))
    for policy,label,color,offset in [("full","36 layers","#253d5b",-.2),("online","KL selector","#ba5c17",0),
                                        ("short","21 layers","#268488",.2)]:
        labelled=False
        for j,a in enumerate(order):
            data=report["tasks"][a]["tracking"].get(policy)
            if data:
                left.plot(100*data["correct"]/data["n"],j+offset,"o",color=color,label=label if not labelled else None)
                labelled=True
    left.set(yticks=y,yticklabels=[names[a] for a in order],xlim=(0,103),xlabel="Correct final answers (%)",title="Variable tracking (256 prompts)")
    left.invert_yaxis()
    left.legend(loc="lower left",fontsize=8)
    for a in order:
        if "online" in report["tasks"][a]["all"]:
            right.plot(range(len(TASKS)),[100*report["tasks"][a][t]["online"]["rate"] for t in TASKS],
                       ".-",label=names[a])
    right.axhline(70,ls="--",color="0.5",lw=1)
    right.set(xticks=range(len(TASKS)),xticklabels=["Math","Tracking","Short key","Mid key","Long key"],
              ylim=(0,103),ylabel="Output slots routed short (%)",title="Single fixed threshold per backbone")
    right.legend(fontsize=8,loc="lower left")
    for ax in (left,right):ax.grid(alpha=.18)
    fig.savefig(folder/"structure-routing.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    import sys
    main("--confirm" in sys.argv[1:])
