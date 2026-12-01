"""Save the observed recall-versus-exposure curves for the matched fixed-depth models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = {"static21": ("Fixed 21", "#0b6d64"),
        "static26": ("Fixed 26", "#955323"),
        "full36": ("Full 36", "#3b4eb4")}


def percentage(counter, hit, total):
    return 100. * counter[hit] / counter[total]


def plot(groups, output):
    fig, panels = plt.subplots(2,2,figsize=(10.4,6.9),sharex=True,layout="constrained")
    axes = panels.ravel()
    values = [
        lambda r: percentage(r["single"],"correct","count"),
        lambda r: r["single"]["recovered_bits_per_parameter"],
        lambda r: percentage(r["report"],"recalled","closed_total"),
        lambda r: percentage(r["report"],"exact","count"),
    ]
    titles = ("Single-attribute greedy recall (%)", "Log-loss gain (bits / parameter)",
              "Closed fields in free reports (%)", "Exact free reports (%)")
    for arm,(label,color) in ARMS.items():
        curve = groups[arm]["curve"]
        for ax,measure in zip(axes,values):
            ax.plot([r["exposure"] for r in curve],[measure(r["dev"]) for r in curve],
                    color=color,linewidth=1.7,marker="o",markersize=4,label=label)
            test = [r for r in curve if "test" in r]
            if test:
                ax.scatter([r["exposure"] for r in test],[measure(r["test"]) for r in test],
                           color=color,marker="x",s=45)
    for ax,title in zip(axes,titles):
        ax.set_title(title,loc="left",fontsize=10.5)
        ax.grid(True,alpha=.23)
        ax.spines[["right","top"]].set_visible(False)
    design = groups["full36"]["design"]["config"]
    axes[0].axhline(100/design["value_alphabet"],color="#666666",linestyle=":",linewidth=.9)
    axes[1].axhline(0,color="#666666",linestyle=":",linewidth=.9)
    for ax in (axes[0],axes[2],axes[3]):
        ax.set_ylim(bottom=0)
    if all(r[split]["report"]["exact"]==0
           for arm in groups.values() for r in arm["curve"]
           for split in ("dev","test") if split in r):
        axes[3].set_ylim(0,1)
        axes[3].text(.5,.52,"0 / 256 at every evaluated depth",ha="center",va="center",
                     transform=axes[3].transAxes,fontsize=10,color="#545454")
    for ax in axes[2:]:
        ax.set_xlabel("Exposures per fact")
    axes[0].legend(frameon=False,ncol=3,loc="best",fontsize=8.5)
    fig.suptitle(f"Closed-book recall · width {design['width']} · {design['nominal_bits']/1e6:g} Mbit",
                 fontsize=13,fontweight="bold")
    fig.supxlabel("Lines: development queries. Crosses: final reserved queries.",fontsize=8.5)
    fig.savefig(output,dpi=180)
    plt.close(fig)


def summarize(root):
    groups={}
    for arm in ARMS:
        block=root/arm
        curve=[json.loads(line) for line in (block/"curve.jsonl").read_text().splitlines()]
        groups[arm]={"design":json.loads((block/"design.json").read_text()),"curve":curve}
    summary={"measurement":{
        "recall":"8192 uniformly sampled facts queried without any other answer values",
        "storage_proxy":"(10 - value-conditioned cross-entropy in bits) multiplied by fact count",
        "free_report":"256 queries with held-out ordered attribute tuples, six closed and two supplied",
        "independent_seed_count":1,
    },"arms":groups}
    temp=root/"summary.tmp"
    temp.write_text(json.dumps(summary,indent=2)+"\n")
    temp.replace(root/"summary.json")
    plot(groups,root/"curve.png")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parsed=parser.parse_args()
    for arm,result in summarize(parsed.directory)["arms"].items():
        for rec in result["curve"]:
            for split in ("dev","test"):
                if split in rec:
                    single,report = (rec[split][k] for k in ("single","report"))
                    print(arm,rec["exposure"],split,str(single["correct"])+"/"+str(single["count"]),
                          f"{single['value_nll_bits']:.4f} bits",f"{single['recovered_bits']/1e6:+.4f} Mbit",
                          f"{report['recalled']}/{report['closed_total']} free recall",
                          f"{report['exact']}/{report['count']} exact")
