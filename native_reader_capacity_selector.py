"""Online layer-18 selector for a report-tuned dynamic 21<->36 checkpoint.

Features: the layer-18 RMS-normalised state (the shared-KV input), i.e. exactly what generate() hands to
the router before the middle Readers run. Targets compare the two paths on teacher-forced report-pool
reports and packed fact queries using log KL, positive gold-token CE gain, or deep-only correctness.
Probe: 192 -> 64 SiLU -> 1. One global threshold is fixed on a separate calibration set, either at a
target short fraction or at the template route's deep fraction. Online test: free-generation reports
(B=64 batched, per-row routes) on dev/test, report-pool and held-out entities, compared with template,
all-short, all-full and random routes with the same deep fraction.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_pointer import write_json

EPS = 1e-6


class Probe(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def collect(net, db, rng, reports, queries, target="kl"):
    """Collect Layer-18 features and compare the two paths on the same target token."""
    feats, targets, kinds = [], [], []
    state = {}
    hook = net.blocks[cap.SHAPE.split].attn_norm.register_forward_hook(lambda m, a, o: state.__setitem__("x", o))
    short = cap.SHAPE.middle(15)

    def run(x, pos, gold):
        full = net(x, ())[:, pos].float().log_softmax(-1)
        f = state["x"][:, pos].float()
        part = net(x, short)[:, pos].float().log_softmax(-1)
        if target == "kl":
            kl = (part.exp()*(part-full)).sum(-1).clamp_min(0)
            return f, torch.log(kl+EPS)
        if target == "ce-gain":
            # Positive iff the deeper path assigns the gold token higher probability.
            return f, (full-part).gather(-1, gold[..., None]).squeeze(-1).clamp_min(0)
        return f, ((part.argmax(-1) != gold) & (full.argmax(-1) == gold)).float()

    for start in range(0, reports, 128):
        n = min(128, reports-start)
        entity = dyn.REPORT_POOL[rng.integers(len(dyn.REPORT_POOL), size=n)]
        attrs = rng.random((n, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
        ids, importance = cap.make_report(db, entity, attrs, rng, "train", cap.RECALL_POSITIONS)
        x = torch.from_numpy(ids[:, :-1]).cuda()
        pos = torch.arange(cap.PREFIX-1, x.shape[1], device="cuda")
        f, t = run(x, pos, torch.from_numpy(ids[:, cap.PREFIX:].copy()).cuda())
        feats.append(f.flatten(0, 1).cpu()); targets.append(t.flatten().cpu())
        kinds.append(torch.from_numpy(np.select([importance == 6, importance == 3], [2, 1], 0).astype(np.int64)).flatten())
    for start in range(0, queries, 128):
        n = min(128, queries-start)
        inputs, labels, select = dyn.replay_batch(db, rng, n, "queries")
        x = torch.from_numpy(inputs).cuda()
        pos = torch.arange(x.shape[1], device="cuda")[select]
        f, t = run(x, pos, torch.from_numpy(labels.copy()).cuda())
        feats.append(f.flatten(0, 1).cpu()); targets.append(t.flatten().cpu())
        kinds.append(torch.full((f.shape[0]*f.shape[1],), 3, dtype=torch.int64))
    hook.remove()
    return torch.cat(feats), torch.cat(targets), torch.cat(kinds)


def fit(feats, targets, steps=4000, *, target="kl"):
    torch.manual_seed(0)
    probe = Probe(feats.shape[1]).cuda()
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4)
    x, y = feats.cuda(), targets.cuda()
    objective = F.binary_cross_entropy_with_logits if target == "deep-correct" else F.mse_loss
    for step in range(steps):
        idx = torch.randint(len(x), (4096,), device="cuda")
        loss = objective(probe(x[idx])[:, 0], y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups:
            g["lr"] = 3e-3*(1-step/steps)
    return probe.eval()


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores)+1)
    pos = labels.sum()
    return float((ranks[labels].sum()-pos*(pos+1)/2)/(pos*(len(labels)-pos)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="report-dynamic run directory with done.json and step-*.safetensors")
    p.add_argument("--entities", type=int, required=True)
    p.add_argument("--fmt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--recipe36", default="ref")
    p.add_argument("--target", choices=("kl", "ce-gain", "deep-correct"), default="kl",
                   help="log KL, positive gold-token CE gain, or only-deep-correct classification")
    p.add_argument("--short-fractions", type=float, nargs="+", default=(.75, .8))
    a = p.parse_args()
    torch.set_num_threads(1)
    dyn.configure(a.entities, a.fmt, a.seed, a.recipe36)
    db = cap.fact_table(a.entities, a.seed)
    done = json.loads((a.run/"done.json").read_text())
    net = narrow_factory(1.0)("full36", a.seed).cuda()
    net.load_state_dict(load_file(str(a.run/f"step-{done['step']}.safetensors")))
    net = net.to(torch.bfloat16).eval()
    out = a.run/("selector" if a.target == "kl" else f"selector-{a.target}")
    out.mkdir(exist_ok=True)

    fx, fy, _ = collect(net, db, np.random.default_rng([5101, a.seed]), 4096, 1024, a.target)
    cx, cy, ck = collect(net, db, np.random.default_rng([5102, a.seed]), 1024, 256, a.target)
    probe = fit(fx, fy, target=a.target)
    save_file({k: v.contiguous() for k, v in probe.state_dict().items()}, str(out/"probe.safetensors"))
    with torch.inference_mode():
        cs = probe(cx.cuda())[:, 0].cpu().numpy()
        fs = probe(fx.cuda())[:, 0].cpu().numpy()
    report_mask = ck.numpy() < 3
    closed = ck.numpy() == 2
    objective = F.binary_cross_entropy_with_logits if a.target == "deep-correct" else F.mse_loss
    cal = dict(probe_params=sum(q.numel() for q in probe.parameters()), target=a.target,
               fit_loss=float(objective(torch.from_numpy(fs), fy)), cal_loss=float(objective(torch.from_numpy(cs), cy)),
               auc_closed_vs_other_report_slots=auc(cs[report_mask], closed[report_mask]),
               mean_target={name: float(cy[ck == k].mean()) for k, name in enumerate(("syntax", "copy", "closed", "query"))})
    if a.target == "kl":
        cal.update(fit_mse=cal["fit_loss"], cal_mse=cal["cal_loss"], mean_log_kl=cal["mean_target"],
                   auc_true_kl_closed_vs_other=auc(cy.numpy()[report_mask], closed[report_mask]))
    template_deep = float(closed[report_mask].mean())
    thresholds = {f"short{f:g}": float(np.quantile(cs[report_mask], f)) for f in a.short_fractions}
    thresholds["template_rate"] = float(np.quantile(cs[report_mask], 1-template_deep))
    cal["thresholds"] = thresholds
    cal["template_deep_fraction_cal"] = template_deep
    print("calibration", json.dumps(cal), flush=True)

    probe_fn = lambda feature: probe(feature.float())  # noqa: E731
    results = dict(calibration=cal)
    for split in ("dev", "test"):
        for group, pool in (("pool", dyn.REPORT_POOL), ("heldout", dyn.HELD_OUT)):
            row = dict(template=dyn.report_scores(net, db, split, (), dyn.template_plan, entities=pool),
                       short=dyn.report_scores(net, db, split, cap.SHAPE.middle(15), entities=pool),
                       full=dyn.report_scores(net, db, split, (), entities=pool))
            for name, th in thresholds.items():
                row[f"selector_{name}"] = dyn.report_scores(net, db, split, (), entities=pool,
                                                            gen_kwargs=dict(probe=probe_fn, threshold=th))
            row["random_template_rate"] = [dyn.report_scores(net, db, split, (), dyn.random_plan(7001+i), entities=pool)
                                           for i in range(4)]
            results[f"{split}/{group}"] = row
            brief = {k: (v["exact"], v["recalled"], v["copied"], round(v["deep_fraction"], 3)) for k, v in row.items()
                     if isinstance(v, dict)}
            print(split, group, "(exact, closed/1536, copied/512, deep)", json.dumps(brief), flush=True)
    write_json(out/"report.json", results)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
