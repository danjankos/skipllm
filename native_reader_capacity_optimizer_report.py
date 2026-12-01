"""Summarize optimizer and address controls on the 1.6 Mbit fact table."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("results/native-reader/capacity/d192-n5000-s147")
ARMS = {
    "reference-26": ("queries", "static26"),
    "reference-36": ("optimizer-baseline", "full36"),
    "more-updates": ("optimizer-more-updates", "full36"),
    "more-updates-26": ("optimizer-more-updates", "static26"),
    "decay-only": ("optimizer-decay-only", "full36"),
    "decay-only-26": ("optimizer-decay-only", "static26"),
    "lr-only": ("optimizer-lr-only", "full36"),
    "lr-and-decay": ("optimizer-lr-and-decay", "full36"),
    "combined-26": ("optimizer-combined", "static26"),
    "combined-36": ("optimizer-combined", "full36"),
}


def control_paths():
    old = ROOT/"queries"
    return {
        "original-26": ("static26",old/"static26/e0150.safetensors"),
        "original-36": ("full36",old/"full36/e0150.safetensors"),
        "combined-26": ("static26",ROOT/"optimizer-combined/static26/e0150.safetensors"),
        "combined-36": ("full36",ROOT/"optimizer-combined/full36/e0150.safetensors"),
        "more-updates-26": ("static26",ROOT/"optimizer-more-updates/static26/e0150.safetensors"),
        "more-updates-36": ("full36",ROOT/"optimizer-more-updates/full36/e0150.safetensors"),
    }


def controls():
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F
    import native_reader_capacity as cap
    from native_reader_pointer import write_json

    torch.set_num_threads(1)
    rng=np.random.default_rng(838299)
    db=cap.fact_table(5000,147)
    count=8192
    # These low-token indices occur with all three high tokens.
    radix=cap.SHAPE.vocab-cap.LO
    shared=len(db)%radix
    group=rng.integers(3,size=count)
    low=rng.integers(shared,size=count)
    attr=rng.integers(cap.ATTRIBUTES,size=count)
    original=radix*group+low
    other_high=radix*((group+rng.integers(1,3,size=count))%3)+low
    other_low=radix*group+(low+rng.integers(1,shared,size=count))%shared
    original_value=torch.from_numpy(db[original,attr].astype(np.int64)).cuda()
    probe_batches=[]
    for inputs,labels,sel,weights,_ in cap.training_batches(db,147,125,125,"queries"):
        if weights is None:
            probe_batches.append((inputs,labels,sel))
        if len(probe_batches)==3:
            break
    diagnostics={}
    checkpoints={"init-26":("static26",None), "init-36":("full36",None)}
    checkpoints.update({name:item for name,item in control_paths().items()
                        if item[1].exists()})
    for name,(arm,path) in checkpoints.items():
        net=cap.model(arm,147).cuda()
        if path:
            net.load_state_dict(load_file(str(path)))
        skip=cap.SHAPE.middle(36-cap.DEPTHS[arm])
        causal={}
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
            for label,entity in (("original",original),("swap-high",other_high),("swap-low",other_low)):
                hi,lo=cap.entities_as_tokens(entity)
                x=np.column_stack((np.full(count,cap.BOS),np.full(count,cap.DRILL),hi,lo,cap.ATTR+attr))
                alternate=torch.from_numpy(db[entity,attr].astype(np.int64)).cuda()
                correct=now_correct=0
                nll=0.
                for start in range(0,count,256):
                    sl=slice(start,start+256)
                    ids=torch.from_numpy(x[sl]).cuda()
                    full=net(ids,skip,last=True,last_reader_only=True)[:,0].float()
                    win=full.argmax(-1)
                    correct+=int((win==original_value[sl]).sum())
                    now_correct+=int((win==alternate[sl]).sum())
                    legal=full[:,cap.VALUE:cap.VALUE+cap.VALUES]
                    nll+=float(F.cross_entropy(legal,original_value[sl]-cap.VALUE,reduction="sum"))
                causal[label]=dict(original_value=correct,visible_key_value=now_correct,count=count,
                                   original_nll_bits=nll/(count*math.log(2)))
        layers=(0,6,12,18,19,30,33,35)
        gradients=[]
        relative_gradients=[]
        for inputs,labels,sel in probe_batches:
            states={}
            def capture(index):
                def record(module,args):
                    states[index]=args[0]
                    states[index].retain_grad()
                return record
            handles=[net.blocks[i].attn_norm.register_forward_pre_hook(capture(i)) for i in layers]
            try:
                x=torch.from_numpy(inputs).cuda()
                y=torch.from_numpy(np.ascontiguousarray(labels)).cuda()
                pos=torch.arange(x.shape[1],device="cuda")[sel]
                net.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=net(x,skip,output_positions=pos)
                    loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
                loss.backward()
                rms={i:states[i].grad.detach().float().square().mean().sqrt().item() for i in layers}
                relative={i:(states[i].detach().float()*states[i].grad.detach().float()).square().mean().sqrt().item()
                          for i in layers}
                gradients.append({str(i):rms[i]/rms[35] for i in layers})
                relative_gradients.append({str(i):relative[i]/relative[35] for i in layers})
            finally:
                for handle in handles:
                    handle.remove()
        diagnostics[name]=dict(key_swap=causal,residual_grad_rms_relative_to_layer35=gradients,
                               proportional_perturbation_grad_relative_to_layer35=relative_gradients)
        print(name,"swap loss",[round(causal[k]["original_nll_bits"],4) for k in causal],
              "first-to-last proportional gradient",round(float(np.mean([g["0"] for g in relative_gradients])),4),
              flush=True)
    write_json(ROOT/"optimizer-controls.json",diagnostics)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read(path):
    return json.loads(path.read_text())


def summarize():
    groups={}
    for key,(branch,arm) in ARMS.items():
        folder=ROOT/branch/arm
        groups[key]={"design":read(folder/"design.json"),"curve":rows(folder/"curve.jsonl"),
                     "final":read(folder/"done-e150.json")}
    data={"arms":groups,"prior_36":read(ROOT/"queries/full36/done-e150.json"),
          "packing_counts":{
              name:read(ROOT/name/"full36/done-e75.json") for name in ("autoregressive","queries")
          }}
    path=ROOT/"optimizer-controls.json"
    if path.exists():
        data["controls"]=read(path)
    (ROOT/"optimizer-summary.json").write_text(json.dumps(data,indent=2)+"\n")
    return data


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(accuracy,loss)=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    colors={
        "reference-26":"#926e41", "reference-36":"#7d8597", "more-updates":"#3182bd",
        "more-updates-26":"#04534d", "decay-only":"#7868b0", "decay-only-26":"#9877b8",
        "lr-only":"#ba873c", "lr-and-decay":"#ad3264",
        "combined-26":"#c05322", "combined-36":"#24563c",
    }
    labels={
        "reference-26":"26 / original", "reference-36":"36 / original",
        "more-updates":"36 / smaller batch", "more-updates-26":"26 / smaller batch",
        "decay-only":"36 / zero decay", "decay-only-26":"26 / zero decay",
        "lr-only":"36 / higher LR", "lr-and-decay":"36 / higher LR + zero decay",
        "combined-26":"26 / all changes", "combined-36":"36 / all changes",
    }
    for key,group in data["arms"].items():
        x=[r["exposure"] for r in group["curve"]]
        y=[r["dev"]["single"] for r in group["curve"]]
        last=group["final"]
        test=last["test"]["single"]
        for panel,fn in ((accuracy,lambda r:100*r["correct"]/r["count"]),(loss,lambda r:r["value_nll_bits"])):
            panel.plot(x,[fn(v) for v in y],color=colors[key],label=labels[key],linewidth=1.65,
                       linestyle="--" if key.startswith("reference") else "-",marker="o",markersize=2.5)
            panel.scatter([last["exposure"]],[fn(test)],marker="x",color=colors[key],s=28)
    accuracy.set(title="Single-field greedy recall",ylabel="Correct (%)",ylim=(0,None))
    loss.set(title="Value log loss",ylabel="Bits per field")
    accuracy.axhline(100/1024,linestyle=":",color="#696969",linewidth=.8)
    loss.axhline(10,linestyle=":",color="#696969",linewidth=.8)
    for panel in (accuracy,loss):
        panel.set_xlabel("Exposures per fact")
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(alpha=.23)
    loss.legend(frameon=False,fontsize=8,ncol=2,loc="best")
    fig.suptitle("Optimizer controls · width 192 · 1.6 Mbit",fontweight="bold")
    fig.supxlabel("Lines: development queries. Crosses: final test queries.",fontsize=8.5)
    fig.savefig(ROOT/"optimizer-curve.png",dpi=185)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls",action="store_true")
    a=parser.parse_args()
    if a.controls:
        controls()
    else:
        data=summarize()
        plot(data)
        for label,group in data["arms"].items():
            final=group["final"]
            test=final["test"]["single"]
            print(label,final["updates"],test["correct"],test["count"],round(test["value_nll_bits"],5))
