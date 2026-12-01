"""Summarize the completed short runs and measured no-router decode ceilings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from native_reader_data import RUN
from native_reader_model import ReaderLM, Shape
from native_reader_train import dump


@torch.inference_mode()
def held_text(arm,seed):
    import math
    folder=RUN/f"{arm}-{seed}"
    net=ReaderLM(Shape(),arm!="dense").to(device="cuda",dtype=torch.bfloat16).eval()
    net.load_state_dict(load_file(str(folder/"weights.safetensors")))
    docs=json.loads((RUN/"eval.json").read_text())["c4"]
    out={}
    for k in ([0] if arm=="dense" else [0,7,11,13,15]):
        bits=[]
        for j in range(0,len(docs),8):
            rows=docs[j:j+8]
            m=max(len(r["ids"]) for r in rows)
            x=torch.zeros(len(rows),m,dtype=torch.long,device="cuda")
            y=torch.full_like(x,-100)
            for i,r in enumerate(rows):
                ids=torch.tensor(r["ids"],device="cuda")
                x[i,1:len(ids)]=ids[:-1]
                y[i,:len(ids)]=ids
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=net(x,net.s.middle(k))
            losses=F.cross_entropy(pred.transpose(1,2).float(),y,reduction="none").sum(1)/math.log(2)
            bits.extend(losses.cpu().tolist())
        out[k]=bits
    dump(folder/"held-bits.json",out)


def plot(timing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.3), sharey=True, layout="constrained")
    for ax, width in zip(axes, (4096, 5120)):
        row = timing[width]["2048"]
        rates = row["measured_fast_tokens_out_of_32"]
        for k, color in zip((7, 11, 15), ("#3566a8", "#14856d", "#aa532c")):
            frac = np.linspace(0, 1, 101)
            ax.plot(frac, 1/(1-frac+frac/row["all_tokens_fast"][str(k)]),
                    color=color, linewidth=1.8, label=f"Skip {k} of 36")
            ax.scatter([.25, .5, .75, 1], [rates[f"{k}/{n}"] for n in (8, 16, 24, 32)],
                       color=color, s=24, zorder=3)
        ax.axhline(1.2, color="#666666", linewidth=.8, linestyle=":")
        ax.set(title=f"Hidden width {width:,}", xlabel="Tokens using the shorter path", xlim=(0,1.02))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Decode speedup over the full 36 layers")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("No-router decode ceiling  |  RTX 4090, batch 1, prefix 2,048", fontsize=14)
    fig.supxlabel("Lines use fixed-path timings. Points are separate runs with interleaved paths.", fontsize=9)
    fig.savefig(RUN/"selector-ceiling.png", dpi=180)
    plt.close(fig)


def summarize():
    config=json.loads((RUN/"design.json").read_text())
    data=json.loads((RUN/"eval.json").read_text())
    sizes=np.array([r["bytes"] for r in data["c4"]])
    seeds=(12891,73193)
    stats={}
    traces={}
    for arm in ("dense","shared","elastic"):
        runs=[]
        bits=[]
        rates=[]
        for seed in seeds:
            p=RUN/f"{arm}-{seed}"
            runs.append(json.loads((p/"eval.json").read_text())["paths"])
            bits.append(json.loads((p/"held-bits.json").read_text()))
            train=json.loads((p/"training.json").read_text())
            rates.append(config["input_tokens"]/train["training_seconds"])
            assert train["parameters"]==247388928
            if arm!="dense":
                restore=json.loads((p/"eval.json").read_text())["restore"]
                assert len(restore["identical_restored_logits_positions"])==2
        traces[arm]=rates
        stats[arm]={}
        for k in runs[0]:
            val=np.array([r[k]["bpb"] for r in runs])
            assert np.allclose(val,[np.sum(r[k])/sizes.sum() for r in bits],atol=2e-6)
            delta=(np.array([r[k] for r in bits])-np.array([r["0"] for r in bits])).mean(0)
            sample=np.random.default_rng(12042).integers(len(sizes),size=(10000,len(sizes)))
            boot=delta[sample].sum(1)/sizes[sample].sum(1)
            stats[arm][k]={"bpb_by_seed":val.tolist(),"mean_bpb":float(val.mean()),
                           "delta_vs_own_full":float(delta.sum()/sizes.sum()),
                           "paired_doc_bootstrap_95_for_fixed_seeds":np.quantile(boot,[.025,.975]).tolist(),
                           "correct_by_seed":{t:[r[k]["tasks"][t]["correct"] for r in runs] for t in data["tasks"]}}
    timing={}
    for width in (768,4096,5120):
        d=json.loads((RUN/"speed"/f"width-{width}.json").read_text())
        mixed=None if width==768 else json.loads((RUN/"speed"/f"mixed-{width}.json").read_text())
        timing[width]={}
        for ctx,sweep in d["contexts"].items():
            full=sweep["median_ms"]["0"]
            row={"median_ms":sweep["median_ms"],"all_tokens_fast":sweep["speedup"],"min_fast_fraction_for_1.2x":{}}
            for k in sweep["speedup"]:
                gain=full-sweep["median_ms"][k]
                req=(full-full/1.2)/gain if gain>0 else None
                row["min_fast_fraction_for_1.2x"][k]=req if req is not None and req<=1 else None
            if mixed:
                row["measured_fast_tokens_out_of_32"]=mixed["contexts"][ctx]["speedup"]
            timing[width][ctx]=row
    result={"input_tokens_each":config["input_tokens"],"seeds":seeds,"bytes_c4":int(sizes.sum()),
            "c4_documents":len(sizes),"held_n_per_task":96,"paths":stats,"timing":timing,
            "training_tokens_per_gpu_second":traces,
            "three_by_10B_4090_days_extrapolation":sum(1e10/np.mean(v) for v in traces.values())/86400}
    dump(RUN/"report.json",result)
    plot(timing)
    for arm,groups in stats.items():
        for k,v in groups.items():
            print(arm,k,round(v["mean_bpb"],5),round(v["delta_vs_own_full"],5))
    print("three x 10B projected GPU days",result["three_by_10B_4090_days_extrapolation"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",nargs="?")
    parser.add_argument("seed",type=int,nargs="?")
    args=parser.parse_args()
    if args.arm:
        held_text(args.arm,args.seed)
    else:
        summarize()
