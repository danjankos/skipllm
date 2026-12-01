"""Score frozen E4B interventions and matched singleton response times."""
import argparse
import csv
import json
import numpy as np
from fractions import Fraction
from statistics import median

import gemma_e4b_score as scoring
from answer_recovery import answer_key, checked_reading, extract, jsonlines
from gemma_e4b_components import ARMS, MASK_NAMES, PILOT, RUN, read, write

scoring.RUN,scoring.BLIND=RUN,RUN/"readings"


def pending(batch):
    scoring.prepare(batch)
    prior={r["id"] for f in scoring.BLIND.glob("*-input.jsonl") for r in jsonlines(f)}
    q={r["id"]:r["question"] for panel in read(RUN/"design.json")["panels"].values() for r in panel}
    for i,f in enumerate(sorted(RUN.glob("end-to-end/*/*.json"))):
        r=read(f)
        key=answer_key("e4b-"+str(r["id"]),r["text"])
        if extract(r) is None and key not in prior:
            prior.add(key)
            path=scoring.BLIND/f"{batch}-{scoring.REVIEWERS[i%3]}-input.jsonl"
            with path.open("a") as out: print(json.dumps({"id":key,"question":q[r["id"]],"output":r["text"]}),file=out)


def report():
    readings={}
    for p in scoring.BLIND.glob("*-input.jsonl"):
        ids={r["id"] for r in jsonlines(p)}
        if ids:
            out=jsonlines(p.with_name(p.name.replace("-input","-output")))
            assert len(ids)==len(out) and ids=={r["id"] for r in out}
            readings.update({r["id"]:r for r in out})
    gold={int(k):Fraction(v) for k,v in read(RUN/"gold.json").items()}
    def value(r,key):
        v=extract(r) or readings[key]
        checked_reading({**v,"id":key},r["text"])
        return Fraction(v["answer"]) if v["answer"] is not None else None
    d={}
    for r in csv.DictReader((PILOT/"answers.csv").open()):
        if r["arm"] not in ["native",*(f"{w}-{m}" for w in ("raw","tuned") for m in MASK_NAMES)]:continue
        a=Fraction(r["answer"]) if r["answer"] else None
        d[r["arm"],int(r["qid"])]={"answer":a,"correct":r["correct"]=="True","eos":r["eos"]=="True"}
    for _,arm,r,k in scoring.records():
        a=value(r,k)
        assert (arm,r["id"]) not in d
        d[arm,r["id"]]={"answer":a,"correct":a==gold[r["id"]],"eos":r["eos"]}
    assert len(d)==(len(ARMS)+5)*len(gold)
    groups={}
    for arm in ["native",*(f"{w}-{m}" for w in ("raw","tuned") for m in MASK_NAMES),*ARMS]:
        vals=[d[arm,i] for i in gold]
        groups[arm]={"n":len(vals),"correct":sum(x["correct"] for x in vals),"capped":sum(not x["eos"] for x in vals),
                     "agree_native":sum(d[arm,i]["answer"] is not None and d[arm,i]["answer"]==d["native",i]["answer"] for i in gold)}
    pairs={}
    for w in ("raw","tuned"):
        for m in MASK_NAMES:
            a=f"{w}-{m}"
            for left,right in [(a,a+"-scale"),(a+"-scale",a+"-ple"),(a+"-ple",a+"-ffn"),
                               (a,a+"-ple"),(a,a+"-ffn"),("native",a+"-ffn")]:
                pairs[left+"/"+right]=scoring.paired(d,list(gold),left,right)
            if w=="raw":
                pairs[a+"-attn/"+a+"-ffn"]=scoring.paired(d,list(gold),a+"-attn",a+"-ffn")
                pairs["native/"+a+"-attn"]=scoring.paired(d,list(gold),"native",a+"-attn")
            else:
                pairs[a+"-full/"+a+"-ffn"]=scoring.paired(d,list(gold),a+"-full",a+"-ffn")
    times={a:median(t) for a,t in read(RUN/"latency.json")["ms_per_token"].items()}
    e2e={}
    for name in ["native","raw-spread8-ffn"]:
        rows=[read(p) for p in sorted((RUN/"end-to-end"/name).glob("*.json"))]
        assert len(rows)==len({r["id"] for r in rows})==12
        e2e[name]={"seconds":sum(r["seconds"] for r in rows),"tokens":sum(r["tokens"] for r in rows),
                   "capped":sum(not r["eos"] for r in rows),
                   "correct":sum(value(r,answer_key("e4b-"+str(r["id"]),r["text"]))==gold[r["id"]] for r in rows)}
    interactions={}
    for m in MASK_NAMES:
        a=f"raw-{m}"
        contrasts=np.array([int(d["native",i]["correct"])-int(d[a+"-attn",i]["correct"])
                            -int(d[a+"-ffn",i]["correct"])+int(d[a+"-ple",i]["correct"]) for i in gold])
        rng=np.random.default_rng(4281)
        bootstrap=rng.choice(contrasts,(20000,len(gold))).mean(1)
        interactions[m]={"both_minus_attention_minus_ffn_plus_ple":int(contrasts.sum()),
                         "delta_pp":100*float(contrasts.mean()),
                         "paired_dev_bootstrap_95_pp":(100*np.quantile(bootstrap,[.025,.975])).tolist()}
    write(RUN/"report.json",{"groups":groups,"paired":pairs,"raw_factorial":interactions,
                             "b1_ms_per_token":times,"single_request_12":e2e})
    with (RUN/"answers.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["arm","qid","answer","correct","eos"])
        for (arm,idx),r in sorted(d.items()): writer.writerow([arm,idx,r["answer"],r["correct"],r["eos"]])
    print(groups,e2e,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch",nargs="?")
    a=p.parse_args()
    pending(a.batch) if a.batch else report()
