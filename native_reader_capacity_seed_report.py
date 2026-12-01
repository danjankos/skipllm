"""Summarise the multi-seed d192 / 5,000-entity replication (seeds-ref vs seeds-split).

Per run: dev recall per milestone, exposures needed to reach 5% / 20% / 50% dev
recall (log-linear interpolation between milestones), test recall at the final
exposure, and the exposure at which the shared, input-independent direction at
the last Reader input (layer 35) falls below 0.3 of the residual energy.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
from native_reader_pointer import write_json

SEEDS = (147, 211, 283)
RECIPES = {"ref": ("seeds-ref", "queries"), "split": ("seeds-split", "optimizer-more-updates")}
ARMS = ("static26", "full36")
COUNT = 8192
THRESHOLDS = (0.05, 0.20, 0.50)
SHARED_LIMIT = 0.3
OUT = cap.ROOT/"seed-sweep.json"


def crossing(xs, ys, level):
    """First exposure where ys reaches level, interpolated linearly in exposure between milestones."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < level <= y1:
            return x0 + (x1-x0)*(level-y0)/(y1-y0)
    return None


def falling(xs, ys, level):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 > level >= y1 and x0 >= 8:
            return x0 + (x1-x0)*(y0-level)/(y0-y1)
    return None


def checkpoint(run_dir, source_dir, exposure):
    for d in (run_dir, source_dir):
        path = d/f"e{exposure:04d}.safetensors"
        if path.exists():
            return path
    return None


@torch.inference_mode()
def shared_fraction(arm, seed, path, exposure):
    db = cap.fact_table(5000, seed)
    for inputs, labels, sel, weights, _ in cap.training_batches(db, seed, exposure+1, 125, "queries"):
        if weights is None:
            break
    net = cap.model(arm, seed).cuda()
    net.load_state_dict(load_file(str(path)))
    skip = cap.SHAPE.middle(36-cap.DEPTHS[arm])
    state = {}
    hook = net.blocks[35].attn_norm.register_forward_pre_hook(lambda m, a: state.__setitem__("x", a[0].float()))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        net(torch.from_numpy(inputs).cuda(), skip, output_positions=torch.arange(inputs.shape[1], device="cuda")[sel])
    hook.remove()
    x = state["x"][:, 4:]
    return float(x.mean(dim=(0, 1)).square().sum()/x.square().sum(-1).mean())


def main():
    runs = {}
    for seed in SEEDS:
        setting = cap.ROOT/f"d{cap.SHAPE.width}-n5000-s{seed}"
        for recipe, (branch, source) in RECIPES.items():
            for arm in ARMS:
                run_dir, source_dir = setting/branch/arm, setting/source/arm
                curve = [json.loads(line) for line in open(run_dir/"curve.jsonl")]
                curve = sorted({r["exposure"]: r for r in curve}.values(), key=lambda r: r["exposure"])
                xs = [r["exposure"] for r in curve]
                acc = [r["dev"]["single"]["correct"]/COUNT for r in curve]
                final = curve[-1]
                shared = {}
                for e in xs:
                    path = checkpoint(run_dir, source_dir, e) if e >= 8 else None
                    if path is not None:
                        shared[e] = shared_fraction(arm, seed, path, e)
                se = sorted(shared)
                runs[f"{recipe}/{arm}/s{seed}"] = dict(
                    recipe=recipe, arm=arm, seed=seed, exposures=xs,
                    dev_correct=[r["dev"]["single"]["correct"] for r in curve],
                    dev_value_nll_bits=[r["dev"]["single"]["value_nll_bits"] for r in curve],
                    updates=[r["updates"] for r in curve],
                    final_exposure=final["exposure"],
                    final_test_correct=final.get("test", {}).get("single", {}).get("correct"),
                    final_recovered_bits=final["dev"]["single"]["recovered_bits"],
                    exposures_to=dict((f"{int(t*100)}%", crossing(xs, acc, t)) for t in THRESHOLDS),
                    shared_layer35={str(e): shared[e] for e in se},
                    shared_below_03=falling(se, [shared[e] for e in se], SHARED_LIMIT),
                )
                r = runs[f"{recipe}/{arm}/s{seed}"]
                print(f"{recipe:5} {arm:8} s{seed} final dev {r['dev_correct'][-1]:5d} test {r['final_test_correct']}"
                      f" to5% {r['exposures_to']['5%']} to20% {r['exposures_to']['20%']} to50% {r['exposures_to']['50%']}"
                      f" shared<0.3 {r['shared_below_03']}", flush=True)
    summary = {}
    for recipe in RECIPES:
        for arm in ARMS:
            group = [runs[f"{recipe}/{arm}/s{s}"] for s in SEEDS]
            summary[f"{recipe}/{arm}"] = dict(
                final_dev_correct=[g["dev_correct"][-1] for g in group],
                final_test_correct=[g["final_test_correct"] for g in group],
                exposures_to_20=[g["exposures_to"]["20%"] for g in group],
                shared_below_03=[g["shared_below_03"] for g in group],
            )
    write_json(OUT, dict(design=dict(seeds=SEEDS, recipes={k: v[0] for k, v in RECIPES.items()}, arms=ARMS,
                                     dev_count=COUNT, thresholds=THRESHOLDS, shared_limit=SHARED_LIMIT,
                                     note="seed 147 continues the original e150 states; seeds 211 and 283 change "
                                          "the fact table, initialisation and data order together"),
                         runs=runs, summary=summary))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
