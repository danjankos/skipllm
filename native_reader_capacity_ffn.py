"""Closed-book capacity with narrowed FFNs (d=192), to locate the fixed 26-layer saturation point.

Runs native_reader_capacity.train unchanged, replacing only the model factory:
every SwiGLU hidden size becomes round(mult*d); Readers after the split keep the
+32 units reassigned from the removed private KV projections, as in the base model.
Results go to branch ffn<mult>-<recipe> under d192-n<entities>-s<seed>, so no
existing run directory is touched.
"""
import argparse
import json
import math
from pathlib import Path
import sys

from torch import nn
import torch

import native_reader_capacity as cap
from native_reader_model import ReaderLM

MILESTONES = (175, 200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500)
RECIPES = {
    "ref": dict(updates_per_batch=1, weight_decay=.02),
    "split": dict(updates_per_batch=2, weight_decay=.01),
}


def narrow_factory(mult):
    def build(arm, seed):
        torch.manual_seed(seed)
        net = ReaderLM(cap.SHAPE, True)
        d = cap.SHAPE.width
        reassigned = round(2*cap.SHAPE.kv_heads*cap.SHAPE.dim/3)
        for i, block in enumerate(net.blocks):
            hidden = round(mult*d) + (reassigned if i > cap.SHAPE.split else 0)
            block.gate_up = nn.Linear(d, 2*hidden, bias=False)
            block.down = nn.Linear(hidden, d, bias=False)
        net.init_weights()
        for i in cap.SHAPE.middle(36-cap.DEPTHS[arm]):
            reader = nn.Module()
            if i == cap.SHAPE.split:
                reader.attn_norm = net.blocks[i].attn_norm
            net.blocks[i] = reader
        return net
    return build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=tuple(cap.DEPTHS))
    p.add_argument("recipe", choices=RECIPES)
    p.add_argument("--entities", type=int, required=True)
    p.add_argument("--seed", type=int, default=147)
    p.add_argument("--exposures", type=int, default=500)
    p.add_argument("--ffn-mult", type=float, default=1.0)
    p.add_argument("--count-only", action="store_true")
    p.add_argument("--const-lr", type=float,
                   help="continue from --parent with a fresh optimizer at this constant LR (96-update warmup)")
    p.add_argument("--parent", type=Path, help="done-eXXXX.json of the run to continue")
    p.add_argument("--wsd", nargs=2, type=int, metavar=("START", "END"),
                   help="stable LR 1e-3, cosine to 1e-4 between START and END (base-module WSD schedule)")
    p.add_argument("--branch-tag", default="", help="suffix for the WSD branch name (stable vs fork)")
    p.add_argument("--resume-from", type=Path, help="resume.pt snapshot to fork with its optimizer state")
    a = p.parse_args()
    if (a.const_lr is None) != (a.parent is None):
        raise ValueError("--const-lr and --parent go together")
    if a.wsd is None and (a.resume_from or a.branch_tag):
        raise ValueError("--resume-from and --branch-tag are WSD options")
    build = narrow_factory(a.ffn_mult)
    if a.count_only:
        print(a.arm, a.ffn_mult, sum(q.numel() for q in build(a.arm, a.seed).parameters()))
        return
    cap.model = build
    cap.MILESTONES = tuple(sorted(set(cap.MILESTONES) | set(MILESTONES)))
    branch = f"ffn{a.ffn_mult:g}-{a.recipe}"
    lr = .001
    if a.const_lr is not None:
        # Constant LR, then a short cosine anneal to 1% over the last ANNEAL exposures, so the
        # final point is not read off a high-LR plateau. ANNEAL-start milestone keeps the pre-anneal state.
        anneal = 50
        branch += f"-const{a.const_lr:g}-anneal{anneal}"
        lr = a.const_lr
        begin = a.exposures - anneal
        cap.MILESTONES = tuple(sorted(set(cap.MILESTONES) | {begin}))

        def constant_then_anneal(peak, updates, per_batch, exposure, wsd_decay=None):
            warm = peak*min(updates/(96*per_batch), 1.)
            fraction = min(1., max(0., (exposure-begin)/anneal))
            return warm*(.01 + .99*(1.+math.cos(math.pi*fraction))/2.)
        cap.learning_rate = constant_then_anneal
    extra = {}
    if a.wsd is not None:
        branch += f"-wsd{a.branch_tag}"
        extra = dict(wsd_decay=tuple(a.wsd), resume_from=a.resume_from)
    out = cap.ROOT/f"d{cap.SHAPE.width}-n{a.entities}-s{a.seed}"/branch/a.arm
    out.mkdir(parents=True, exist_ok=True)
    (out/"ffn.json").write_text(json.dumps(dict(ffn_mult=a.ffn_mult, hidden=round(a.ffn_mult*cap.SHAPE.width),
                                                reader_extra=round(2*cap.SHAPE.kv_heads*cap.SHAPE.dim/3))) + "\n")
    recipe = RECIPES[a.recipe]
    cap.train(argparse.Namespace(arm=a.arm, seed=a.seed, entities=a.entities, exposures=a.exposures, batch=125,
                                 lr=lr, weight_decay=recipe["weight_decay"],
                                 updates_per_batch=recipe["updates_per_batch"], cuda_graphs=True,
                                 recall_only=True, packing="queries", branch=branch, parent=a.parent, **extra))


if __name__ == "__main__":
    sys.exit(main())
