"""Collect the matched report interventions and memory learning curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/native-reader/capacity")


def read(path):
    return json.loads(path.read_text())


def curve(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def collect():
    extract = ROOT/"d192-n1000-s147/report-tuning"
    packing = ROOT/"d192-n5000-s147"
    transfer = ROOT/"d192-n50000-s147/queries-e25"
    paired = extract/"paired-report-eval.json"
    return {
        "extraction": {
            "anchors":{file.stem:read(file) for file in sorted(extract.glob("anchor*.json"))},
            "matched_interventions": read(paired) if paired.exists() else {},
            "adapted": {
                file.parent.name:dict(result=read(file),curve=curve(file.with_name("curve.jsonl")))
                for file in sorted(extract.glob("*/done.json"))
            },
        },
        "packing": {
            f"{file.parent.parent.name}/{file.parent.name}": {
                "curve":curve(file), "design":read(file.with_name("design.json")),
                "snapshots":{snap.stem:read(snap) for snap in sorted(file.parent.glob("done*.json"))}
            }
            for file in sorted(packing.glob("*/*/curve.jsonl"))
        },
        "packing_controls":read(packing/"e0075-packing-controls.json"),
        "transfer": {
            file.parent.name: dict(result=read(file), curve=curve(file.with_name("curve.jsonl")))
            for file in sorted(transfer.glob("*/done-e32.json"))
        },
    }


def plot(data,path):
    fig, (reports,recall,logloss)=plt.subplots(1,3,figsize=(13.4,4.5),layout="constrained")
    palette={"static26":"#925319","full36":"#3b4eb4"}
    methods={"autoregressive":"--","queries":"-","queries-lr-restart":":"}
    for name,group in data["extraction"]["adapted"].items():
        rows=group["curve"]
        ai=rows[0]["dev"]["report"]["count"]
        c=("#3b4eb4" if name=="copy-first" else "#925319" if name=="copy-first-static26" else "#287e70")
        reports.plot([r["step"] for r in rows],[100*r["dev"]["report"]["exact"]/ai for r in rows],
                     label=name,color=c,marker="o",markersize=3)
        point=group["result"]
        reports.scatter(point["step"],100*point["test"]["report"]["exact"]/ai,color=c,marker="x")
    for name,group in data["packing"].items():
        recipe,arm=name.split("/")
        x=[r["exposure"] for r in group["curve"]]
        stats=[r["dev"]["single"] for r in group["curve"]]
        label=name.replace("autoregressive","AR").replace("queries-lr-restart","LR restart")
        recall.plot(x,[100*r["correct"]/r["count"] for r in stats],label=label,
                    color=palette[arm],linestyle=methods[recipe],marker="o",markersize=2.4)
        logloss.plot(x,[r["value_nll_bits"] for r in stats],color=palette[arm],
                     linestyle=methods[recipe],marker="o",markersize=2.4)
    for ax in (reports,recall,logloss):
        ax.grid(alpha=.24)
        ax.spines[["right","top"]].set_visible(False)
    reports.set(title="Exact free reports · 0.32 Mbit",xlabel="Adaptation updates",ylabel="Reports (%)",ylim=(0,102))
    reports.legend(frameon=False,fontsize=8,loc="center right")
    recall.set(title="Single-field recall · 1.6 Mbit",xlabel="Exposures per fact",ylabel="Correct (%)",ylim=(0,None))
    logloss.set(title="Value log loss · 1.6 Mbit",xlabel="Exposures per fact",ylabel="Bits per field")
    logloss.axhline(10,color="#666666",linestyle=":",linewidth=.8)
    logloss.legend(*recall.get_legend_handles_labels(),frameon=False,fontsize=7,loc="best")
    fig.savefig(path,dpi=185)
    plt.close(fig)


if __name__=="__main__":
    data=collect()
    temp=ROOT/"followup.tmp"
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(ROOT/"followup.json")
    plot(data,ROOT/"followup.png")
    for group,collection in data.items():
        if group=="packing":
            for name,arm in collection.items():
                last=arm["curve"][-1]
                split="test" if "test" in last else "dev"
                row=last[split]["single"]
                print(name,last["exposure"],split,row["correct"],row["count"],round(row["value_nll_bits"],4))
    for name,group in data["extraction"]["adapted"].items():
        print(name,group["result"]["test"]["report"])
