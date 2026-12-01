"""Aggregate paired quality and request latency for the two native Reader studies."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("results/native-reader")


def interval(samples):
    return np.quantile(samples,[.025,.975]).tolist()


def quality_pair(left,right):
    rng=np.random.default_rng(24379)
    delta=np.asarray(left,dtype=np.float64)-np.asarray(right,dtype=np.float64)
    estimates=delta[rng.integers(len(delta),size=(4096,len(delta)))].mean(axis=1)
    return dict(delta_pp=float(100*delta.mean()), ci95_pp=interval(100*estimates),
                better=int((delta>0).sum()), worse=int((delta<0).sum()))


def timing_pair(left,right):
    common=sorted(left.keys() & right.keys())
    a=np.array([np.mean(left[i]) for i in common])
    b=np.array([np.mean(right[i]) for i in common])
    rng=np.random.default_rng(8097)
    ix=rng.integers(len(common),size=(4096,len(common)))
    return dict(requests=len(common),mean_ms=float(a.mean()),base_ms=float(b.mean()),
                ratio=float(a.mean()/b.mean()),ci95_ratio=interval(a[ix].mean(1)/b[ix].mean(1)))


def timing_stats(path):
    per_path=defaultdict(lambda:defaultdict(list))
    verification=defaultdict(dict)
    pp=path/"timing.json"
    if not pp.exists():
        return {},{}
    for row in json.loads(pp.read_text())["records"]:
        per_path[row["name"]][row["id"]].append(row["ms"])
        verification[row["name"]][row["id"]]=row
    return per_path,verification


def compare_run(done,domain):
    folder=done.parent
    metadata=json.loads(done.read_text())
    training={}
    for arm in ("static21","static26","full36","elastic"):
        stages=sorted((folder.parent/arm).glob("done-*.json"))
        training[arm]=sorted((json.loads(p.read_text()) for p in stages),key=lambda stage:stage["steps"])
    quality=json.loads((folder/"quality.json").read_text())
    rows=json.loads((folder/"predictions.json").read_text())
    peak="exact" if domain=="closed-book" else "all_values"
    time,b1=timing_stats(folder)
    measurements={}
    matches={}
    for policy,run in quality.items():
        path_time=time.get(policy)
        if path_time:
            paired=b1[policy]
            exact_drift=sum(row["exact"]!=rows[policy][i]["exact"] for i,row in paired.items())
            value_drift=sum(row["values"]!=rows[policy][i]["values"] for i,row in paired.items())
            run["b1"]=dict(ms=float(np.mean([np.mean(s) for s in path_time.values()])),count=len(path_time),
                           tokens_per_request=float(np.mean([r["tokens"] for r in paired.values()])),
                           repeat_end_to_end=True,exact_drift=exact_drift,value_drift=value_drift)
        measurements[policy]=run
    fixed=[name for name in rows if name.startswith(("static21/","static26/","full36/"))]
    fixed+=["elastic21/report","elastic36/report"] if domain=="closed-book" else ["elastic21/compact","elastic36/compact"]
    fixed.extend(k for k in rows if k.startswith("random-"))
    for policy in ("selector","prompt-rule"):
        for base in fixed:
            name=f"{policy} versus {base}"
            result=quality_pair([r[peak] for r in rows[policy]],[r[peak] for r in rows[base]])
            result["metric"]=peak
            if policy in time and base in time:
                result["timing"]=timing_pair(time[policy],time[base])
            matches[name]=result
    if domain=="reasoning-length":
        for arm in ("static21","static26","full36"):
            compact,scratch=f"{arm}/compact",f"{arm}/scratch"
            result=quality_pair([r[peak] for r in rows[scratch]],[r[peak] for r in rows[compact]])
            result["metric"]=peak
            if scratch in time:
                result["timing"]=timing_pair(time[scratch],time[compact])
            matches[f"{scratch} versus {compact}"]=result
    calibration=json.loads((folder/"probe.json").read_text())["locked"]
    return dict(device=metadata["device"],test_series=metadata.get("test_series",0),training=training,
                results=measurements,comparisons=matches,calibration=calibration,path=str(folder))


def make():
    report={}
    for domain in ("closed-book","reasoning-length"):
        groups={}
        for done in sorted((ROOT/domain).glob("*/free-*/done.json")):
            groups[f"{done.parts[-3]}/{done.parts[-2]}"]=compare_run(done,domain)
        report[domain]=groups
    (ROOT/"two-scenarios.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    for study,groups in make().items():
        for name,group in groups.items():
            print(study,name)
            for run,s in group["results"].items():
                if run.startswith("random-"):
                    continue
                timing = f" {s['b1']['ms']:.2f}ms" if "b1" in s else ""
                print(f"  {run:19s} values {s['values']}/{s['value_total']} all {s['all_values']}/{s['count']}"
                      f" exact {s['exact']} tokens {s['mean_tokens']:.2f} short {100*s['short']:.1f}%"+timing)
