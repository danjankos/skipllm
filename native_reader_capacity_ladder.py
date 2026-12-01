"""Teacher-forced recall when the statement format is moved step by step toward the report format.

For each pre-training mother checkpoint, 512 report-pool entities x 8 attributes. Every sequence is
[BOS REPORT HI LO STYLE <k prompt pairs> START body(8 fields) EOS]; the body uses report syntax.
  k=0            : statement layout over the 8 report attributes
  k=1,2,4,8 blank: the first k prompt pairs show (attribute, BLANK)
  k=8 true       : all prompt values are the true table values (a copy would also be correct)
  k=8 report     : the real report prompt, 6 BLANK and 2 random supplied values (cap.make_report)
Reports value-slot accuracy and mean cross-entropy over the 1,024 values, on the slots whose prompt
value is BLANK or absent. Uniform guessing is ln(1024) = 6.93 nats. Writes ladder.json next to the
checkpoint list given on the command line.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import native_reader_capacity as cap
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_multiformat import held_out
from native_reader_pointer import write_json


def build(db, entity, attrs, values, k, prompt_values, style):
    n = len(entity)
    hi, lo = cap.entities_as_tokens(entity)
    head = [np.full(n, cap.BOS), np.full(n, cap.REPORT), hi, lo, cap.STYLE+style]
    for j in range(k):
        head += [cap.ATTR+attrs[:, j], prompt_values[:, j]]
    head.append(np.full(n, cap.START))
    prefix = np.stack(head, axis=1)
    body = np.zeros((n, 4*cap.REPORT_FIELDS), dtype=np.int64)
    rows = np.arange(n)[:, None]
    begin = 4*np.arange(cap.REPORT_FIELDS)[None, :]
    offset = 1+(attrs+style[:, None]) % 2
    body[rows, begin] = cap.ATTR+attrs
    body[rows, begin+offset] = values
    body[rows, begin+3-offset] = cap.IS
    body[rows, begin+3] = cap.STOP
    seq = np.concatenate((prefix, body, np.full((n, 1), cap.EOS)), axis=1)
    slots = prefix.shape[1]+begin+offset          # positions of value tokens in seq
    return seq, slots


@torch.inference_mode()
def score(net, skip, seq, slots, gold, mask):
    x = torch.from_numpy(seq[:, :-1]).cuda()
    logits = net(x, skip).float()
    rows = torch.arange(len(seq), device="cuda")[:, None]
    at = logits[rows, torch.from_numpy(slots-1).cuda()]           # predicts the token at `slots`
    legal = at[..., cap.VALUE:cap.VALUE+cap.VALUES]
    g = torch.from_numpy(gold-cap.VALUE).cuda()
    ce = F.cross_entropy(legal.flatten(0, 1), g.flatten(), reduction="none").view_as(g)
    ok = at.argmax(-1) == torch.from_numpy(gold).cuda()
    m = torch.from_numpy(mask).cuda()
    return dict(correct=int(ok[m].sum()), count=int(m.sum()), ce=float(ce[m].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", nargs="+", help="seed:arm:path")
    p.add_argument("--heldout", action="store_true", help="sample held-out entities (never in report training)")
    a = p.parse_args()
    torch.set_num_threads(1)
    results = {}
    for spec in a.checkpoints:
        seed, arm, path = spec.split(":", 2)
        seed = int(seed)
        db = cap.fact_table(40000, seed)
        rng = np.random.default_rng([4471, seed])
        every_entity = np.arange(40000)
        pool = every_entity[held_out(every_entity)] if a.heldout else every_entity[~held_out(every_entity)]
        entity = rng.choice(pool, 512, replace=False)
        attrs = rng.random((512, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
        style = rng.integers(2, size=512)
        values = db[entity[:, None], attrs].astype(np.int64)
        net = narrow_factory(1.0)(arm, seed).cuda()
        net.load_state_dict(load_file(path))
        net = net.to(torch.bfloat16).eval()
        skip = cap.SHAPE.middle(36-cap.DEPTHS[arm])
        blank = np.full((512, cap.REPORT_FIELDS), cap.BLANK)
        every = np.ones((512, cap.REPORT_FIELDS), dtype=bool)
        row = {}
        for k in (0, 1, 2, 4, 8):
            seq, slots = build(db, entity, attrs, values, k, blank, style)
            row[f"k{k}_blank"] = score(net, skip, seq, slots, values, every)
            if k:
                first = np.zeros_like(every); first[:, :k] = True
                row[f"k{k}_blank"]["listed_fields"] = score(net, skip, seq, slots, values, first)
        seq, slots = build(db, entity, attrs, values, 8, values, style)
        row["k8_true_values"] = score(net, skip, seq, slots, values, every)
        ids, imp = cap.make_report(db, entity, attrs, np.random.default_rng([4472, seed]), "train")
        rel = np.where(imp == 6)
        slots_r = (cap.PREFIX+rel[1]).reshape(512, cap.RECALL_POSITIONS)
        gold_r = ids[:, cap.PREFIX:][rel].reshape(512, cap.RECALL_POSITIONS)
        row["k8_report"] = score(net, skip, ids, slots_r, gold_r, np.ones_like(gold_r, dtype=bool))
        results[f"s{seed}/{arm}/{Path(path).parent.parent.name}/{Path(path).stem}"] = dict(path=path, heldout=a.heldout, **row)
        print(f"s{seed} {arm:8} {Path(path).parent.parent.name:28} {Path(path).stem} heldout={a.heldout} " + " | ".join(
            f"{name} {v['correct']}/{v['count']} ce {v['ce']:.2f}" for name, v in row.items()), flush=True)
        del net
    write_json(a.out, dict(protocol=__doc__, uniform_ce=math.log(cap.VALUES), results=results))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
