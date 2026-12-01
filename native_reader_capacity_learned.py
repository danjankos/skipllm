"""Jointly adapt 21/36-layer Reader paths and a pre-Reader gate on plain reports."""

import argparse
import json
import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_selector import Probe
from native_reader_dense_train import store_weights
from native_reader_pointer import write_json


def step_loss(net, probe, ids, labels, positions, force_full, hard, target, cost, linear_ste=False):
    def ce(logits):
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        if force_full:
            return ce(net(ids, output_positions=positions)).mean(), None

        feature = []
        hook = net.blocks[net.s.split].attn_norm.register_forward_hook(
            lambda _module, _inputs, output: feature.append(output.index_select(1, positions))
        )
        try:
            full = ce(net(ids, output_positions=positions))
        finally:
            hook.remove()
        short = ce(net(ids, net.s.middle(15), output_positions=positions))
        with torch.autocast("cuda", enabled=False):
            scores = probe(feature[0].float()).flatten()
        probability = scores.sigmoid()
        routed = (scores > 0.).float()
        # The linear surrogate retains a gradient after sigmoid saturates.
        surrogate = scores * .25 if linear_ste else probability
        deep = routed + (surrogate - surrogate.detach()) if hard else probability
        task_loss = (short + deep * (full - short)).mean()
        loss = task_loss + cost * (deep.mean() - target).relu().square()
    return loss, routed.detach()


def assess(net, probe, db, split, route=True):
    ev = deepcopy(net).to(torch.bfloat16).eval()
    score = dict(full=dyn.report_scores(ev, db, split, (), entities=dyn.HELD_OUT))
    if route:
        score["short"] = dyn.report_scores(ev, db, split, net.s.middle(15), entities=dyn.HELD_OUT)
        score["selector"] = dyn.report_scores(
            ev, db, split, (), entities=dyn.HELD_OUT,
            gen_kwargs=dict(probe=probe, threshold=0.),
        )
    return score


def run(a):
    torch.set_num_threads(1)
    dyn.configure(a.entities, "multicopy", a.seed)
    db = cap.fact_table(a.entities, a.seed)
    net = narrow_factory(1.)("full36", a.seed).cuda()
    net.load_state_dict(load_file(str(a.checkpoint)))
    torch.manual_seed(a.seed)
    probe = Probe(net.s.width).cuda()
    with torch.no_grad():
        probe.net[-1].weight.zero_()
        probe.net[-1].bias.fill_(math.log(.95/.05))
    opt = torch.optim.AdamW(
        [{"params": net.parameters(), "lr": a.lr}, {"params": probe.parameters(), "lr": a.probe_lr}],
        betas=(.9, .95), fused=True,
    )
    params = tuple(net.parameters()) + tuple(probe.parameters())
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    curve = out / "curve.jsonl"
    if curve.exists():
        raise FileExistsError(curve)
    write_json(out / "design.json", {**vars(a), "checkpoint": str(a.checkpoint), "out": str(out),
               "threshold": 0., "device": torch.cuda.get_device_name(), "gate_start": "full-depth dev exact",
               "schedule": "forced full warmup, half-cosine budget ramp, hard STE after midway"})
    activation = None
    gate_rng = np.random.default_rng([61023, a.seed])
    window, forced = 0., 0
    for step in range(1, a.steps + 1):
        rng = np.random.default_rng([963407, a.seed, step])
        entity = rng.choice(dyn.REPORT_POOL, a.batch)
        attrs = rng.random((a.batch, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
        ids, _ = cap.make_report(db, entity, attrs, rng, "train")
        x = torch.from_numpy(ids[:, :-1].copy()).cuda()
        labels = torch.from_numpy(ids[:, cap.PREFIX:].copy()).cuda()
        positions = torch.arange(cap.PREFIX-1, x.shape[1], device="cuda")
        progress = 0. if activation is None else (step - activation) / max(a.steps - activation, 1)
        cost = a.max_cost * .5 * (1. - math.cos(math.pi * progress))
        full = activation is None or gate_rng.random() < a.force_full
        opt.zero_grad(set_to_none=True)
        loss, routed = step_loss(net, probe, x, labels, positions, full, progress >= .5,
                                 a.target, cost, a.linear_ste)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        window += loss.item()
        forced += int(full)
        if step % a.eval_every == 0 or step == a.steps:
            scores = assess(net, probe, db, "dev", route=activation is not None)
            full_score = scores["full"]
            if (activation is None and step >= a.warmup and
                    full_score["exact"] / full_score["count"] >= a.warm_exact):
                activation = step
            tick = dict(step=step, activation=activation, cost=cost,
                        forced_full_steps=forced, window_loss=window/min(step % a.eval_every or a.eval_every, step),
                        last_hard_deep_fraction=None if routed is None else routed.mean().item(), dev=scores)
            with curve.open("a") as f:
                f.write(json.dumps(tick) + "\n")
            selected = scores.get("selector")
            print(step, "full", full_score["exact"], "gate", activation,
                  "selector", None if selected is None else (selected["exact"], selected["deep_fraction"]), flush=True)
            window = 0.

    store_weights(net, out / "model.safetensors")
    save_file({key: value.detach().cpu().contiguous() for key, value in probe.state_dict().items()},
              str(out / "probe.safetensors"))
    write_json(out / "done.json", dict(step=a.steps, activation=activation, forced_full_steps=forced,
                                     dev=scores, test=assess(net, probe, db, "test")))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--entities", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--warm-exact", type=float, default=.8)
    parser.add_argument("--eval-every", type=int, default=256)
    parser.add_argument("--force-full", type=float, default=.05)
    parser.add_argument("--target", type=float, default=.2)
    parser.add_argument("--max-cost", type=float, default=1.)
    parser.add_argument("--linear-ste", action="store_true", help="use the logit as the hard gate's gradient surrogate")
    run(parser.parse_args())
