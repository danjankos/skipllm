"""Aggregate paired long-trace accuracy and keep each test map intact in uncertainty estimates."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from native_reader_pointer import BATCH, DEV, ROOT, TEST, make_batch, training_batch, write_json
from native_reader_pointer_eval import CASES

MIXED = ("8/light","8/heavy","24/light","24/heavy")
SEEDS = (11, 29)


def read(path):
    return json.loads(path.read_text())


def metrics(record, keys):
    selected = [record["cells"][k]["metrics"] for k in keys]
    count = sum(m["count"] for m in selected)
    data = {k:sum(m[k] for m in selected) for k in ("final","exact_trace","has_final","stopped")}
    data["count"] = count
    data["deep_fraction"] = sum(m["deep_fraction"] * m["mean_length"] * m["count"] for m in selected) / sum(
        m["mean_length"] * m["count"] for m in selected)
    return data


def compare(ordered_pairs):
    differences = []
    out = {}
    for seed,(left,right) in zip(SEEDS,ordered_pairs):
        rows = []
        for k in MIXED:
            a,b = left["cells"][k]["items"], right["cells"][k]["items"]
            assert [r["id"] for r in a] == [r["id"] for r in b]
            rows.append([int(x["correct"])-int(y["correct"]) for x,y in zip(a,b)])
        matrix = np.asarray(rows)
        differences.append(matrix.mean(axis=0))
        out[str(seed)] = {"gain":int((matrix==1).sum()),"loss":int((matrix==-1).sum()),"pp":100*matrix.mean()}
    by_map = np.asarray(differences).mean(axis=0)
    rng = np.random.default_rng(290380)
    boot = rng.choice(by_map,size=(20000,len(by_map)),replace=True).mean(axis=1)
    out["pooled"] = {"pp":100*by_map.mean(),"map_bootstrap_ci_pp":(100*np.quantile(boot,[.025,.975])).tolist(),
                     "independent_test_maps":len(by_map),"data_seeds":len(SEEDS)}
    return out


def data_audit():
    exposure=read(Path("results/native-reader/high-density/selector/exposure.json"))
    old={}
    for branch in ("usual","full-only"):
        phases=[exposure[k] for k in ("pilot","primary","extension",branch)]
        old[branch]={"input_tokens":sum(p["tokens_per_step"]*p["steps"] for p in phases),
                     "full_path_tokens":sum(p["tokens_per_step"]*p["histogram"]["0"] for p in phases),
                     "middle_branch_executed_tokens":[sum(p["tokens_per_step"]*p["middle_executions"][i] for p in phases)
                                                      for i in range(15)]}
    test_maps = set()
    dev_maps = set()
    for split,count,keys in ((DEV,96,dev_maps),(TEST,256,test_maps)):
        for r,d in CASES:
            maps=make_batch(split,0,count,r,d)[4]
            keys.update(m.astype("u1").tobytes() for m in maps)
    ladder_maps={m.astype("u1").tobytes() for m in make_batch(DEV,1,256,8,1)[4]}
    assert not dev_maps & test_maps and not ladder_maps & (dev_maps | test_maps)
    train={}
    across=set()
    for seed in SEEDS:
        seen=set()
        totals=Counter()
        times={}
        for step in range(4608):
            batch=training_batch(step,seed)
            keys=[m.astype("u1").tobytes() for m in batch[4]]
            seen.update(keys)
            totals["input_tokens"]+=batch[0].size+batch[1].size-BATCH
            totals["supervised_generated_tokens"]+=batch[1].size
            totals["state_updates"]+=batch[2].size
            totals["five_hop_updates"]+=int((batch[3]==5).sum())
            if step+1 in (768,1536,2579,2588,3072,4608):
                times[str(step+1)]={**totals,"unique_maps":len(seen)}
        assert not seen & (dev_maps|test_maps|ladder_maps|across)
        across |= seen
        train[str(seed)]=times
    write_json(ROOT/"data-audit.json",{"parent_exposure":old,"fresh_training":train,"distinct_dev_maps":len(dev_maps),
                                       "distinct_test_maps":len(test_maps),"distinct_ladder_dev_maps":len(ladder_maps),"train_dev_test_table_overlap":0})


def report():
    result={}
    configs=[("static21","short"),("full36","full"),("replay-static21","short"),("replay-full36","full"),
             ("elastic","full"),("elastic","short"),("elastic","by-hop"),("elastic","matched")]
    rows={}
    curves={}
    comparable={}
    for arm,route in configs:
        name=arm+"/"+route
        comparable[name]={}
        for seed in SEEDS:
            folder=ROOT/f"{arm}-{seed}"
            data=read(folder/f"test-4608-{route}.json")
            comparable[name][seed]=data
            rows[f"{name}-{seed}"]={group:metrics(data,keys) for group,keys in
                (("mixed",MIXED),("all",list(data["cells"])),("one",["8/1","24/1"]),("five",["8/5","24/5"]))}
            checkpoints=sorted(folder.glob(f"dev-*-{route}.json"),key=lambda p:int(p.name.split('-')[1]))
            curves[f"{name}-{seed}"]={p.name.split('-')[1]:metrics(read(p),MIXED) for p in checkpoints}
    pairs={}
    for left,right in (("full36/full","static21/short"),("full36/full","replay-full36/full"),
                       ("static21/short","replay-static21/short"),("elastic/by-hop","elastic/matched"),
                       ("elastic/by-hop","elastic/short"),("elastic/full","elastic/short")):
        pairs[left+" minus "+right]=compare([(comparable[left][s],comparable[right][s]) for s in SEEDS])
    controls={}
    for r,d in CASES:
        _,_,states,_,_,initial=make_batch(TEST,0,256,r,d)
        controls[f"{r}/{d}"]=int((states[:,-1]==initial).sum())
    hist={}
    for arm in ("static21","full36"):
        for seed in SEEDS:
            cells=read(ROOT/f"{arm}-{seed}"/"history-test.json")["cells"]
            merged={}
            for k in MIXED:
                for tag,c in cells[k].items():
                    tally=merged.setdefault(tag,[0,0])
                    tally[0]+=c[0]
                    tally[1]+=c[1]
            hist[f"{arm}-{seed}"]=merged
    ladder = {}
    for arm in ("static21","full36"):
        for seed in SEEDS:
            folder = ROOT/f"{arm}-{seed}"
            ladder[f"{arm}-{seed}"] = {str(step):read(folder/f"dev-first-hop-{step}.json")["first_state"]
                                       for step in (1536,4608)}
            fresh = read(folder/"extended.json")
            replay = read(ROOT/f"replay-{arm}-{seed}"/"extended.json")
            for k in ("step","batch","tokens","target_tokens","prompts","trainable_params","device"):
                assert fresh[k] == replay[k], (arm,seed,k)
    result["new_first_state_dev"] = ladder
    result.update({"fresh_test":rows,"development":curves,"paired_mixed_test":pairs,"return_initial_state_control":controls,
                   "gold_history_mixed_transitions":hist})
    write_json(ROOT/"report.json",result)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    r = read(ROOT / "report.json")
    a = read(ROOT / "data-audit.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.4), layout="constrained")
    palette = {"static21":"#126583","full36":"#b24626"}
    for arm,route in (("static21","short"),("full36","full")):
        for seed,marker in ((11,"o"),(29,"s")):
            curve = r["development"][f"{arm}/{route}-{seed}"]
            ordered = sorted(curve,key=int)
            x = [a["fresh_training"][str(seed)][step]["input_tokens"]/1e6 for step in ordered]
            y = [100*curve[step]["final"]/curve[step]["count"] for step in ordered]
            left.plot(x,y,color=palette[arm],marker=marker,linestyle="-" if seed==11 else "--",
                      label=f"{arm} · data seed {seed}",linewidth=1.6,markersize=4)
    left.set(xlabel="Additional training input tokens (millions)", ylabel="Final answer correct (%)",
             title="Mixed programs · development maps")
    left.legend(fontsize=8,frameon=False,ncol=2)
    labels = ["One hop, new","Five hops, new","Five hops, seen"]
    for arm,offset in (("static21",-.18),("full36",.18)):
        hist = [r["gold_history_mixed_transitions"][f"{arm}-{seed}"] for seed in SEEDS]
        y = [100*np.mean([h[k][0]/h[k][1] for h in hist]) for k in ("1/new","5/new","5/seen")]
        right.bar(np.arange(3)+offset,y,width=.34,color=palette[arm],label=arm)
    right.set(xticks=np.arange(3),xticklabels=labels,ylabel="Next state correct (%)",ylim=(0,110),
              title="Given correct history · fresh test maps")
    right.legend(fontsize=8,frameon=False)
    for ax in (left,right):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    fig.savefig(ROOT/"data-scaling.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    import sys
    if "--audit" in sys.argv:
        data_audit()
    else:
        report()
        plot()
