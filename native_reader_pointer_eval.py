"""Greedy paired evaluation on fresh random maps, with a separate teacher-forced transition diagnostic."""
import argparse
import hashlib
import json

import numpy as np
import torch

from native_reader_pointer import (BAR, DEV, EOS, FINAL, ROOT, TEST, ZERO, make_batch, model, write_json)

CASES = [(r, d) for r in (8, 24) for d in (1, "light", "heavy", 5)]


def host(tensor):
    return tensor.detach().cpu().numpy()


@torch.inference_mode()
def evaluate(net, split, rounds, density, count, route):
    prefix, answer, states, hops, maps, initial = make_batch(split, 0, count, rounds, density)
    pre = torch.tensor(prefix, device="cuda")
    target = torch.tensor(answer, device="cuda")
    skip = net.s.middle(15) if route == "short" else ()
    both = route in ("by-hop", "matched")
    full = torch.cat((pre, target[:, :-1]), 1)
    logits = net(full, skip)[:, -target.size(1):]
    values = logits[:, 1:-3:2].argmax(-1)
    teacher_hits = host(values == target[:, 1:-3:2])
    del logits
    # Only state digits for hard updates need deep compute in the task-informed route.
    plan = np.zeros((count, answer.shape[1]+8), dtype=bool)
    plan[:, 1:rounds*2:2] = hops == 5
    if route == "matched":
        rng = np.random.default_rng(91872 + rounds)
        for i in range(count):
            rng.shuffle(plan[i, 1:rounds*2:2])
    cap = plan.shape[1]
    cache = net.allocate(count, pre.size(1) + cap)
    emitted = np.full((count, cap), EOS)
    deep = np.zeros(count, dtype=int)
    live = np.ones(count, dtype=bool)
    ids, pos = pre, 0
    for j in range(cap):
        choose = plan[:, j] if both else np.full(count, route == "full")
        deep += choose & live
        def pred(k):
            return net(ids, net.s.middle(k), cache, pos, True, last_reader_only=True)[:, 0].argmax(-1)
        if choose.all():
            nxt = pred(0)
        elif not choose.any():
            nxt = pred(15)
        else:
            # Both evaluations overwrite identical Writer caches on this same history.
            nxt = torch.where(torch.as_tensor(choose, device="cuda"), pred(0), pred(15))
        ids = nxt[:, None]
        pos += pre.shape[1] if j == 0 else 1
        emitted[:, j] = host(nxt)
        live &= emitted[:, j] != EOS
        if not live.any():
            break
    records = []
    for i in range(count):
        raw = emitted[i].tolist()
        stopped = EOS in raw[:j+1]
        seq = raw[:raw.index(EOS)] if stopped else raw[:j+1]
        finals = [seq[n+1]-ZERO for n in range(len(seq)-1) if seq[n] == FINAL and ZERO <= seq[n+1] < ZERO+8]
        pred_states = [seq[n+1]-ZERO for n in range(len(seq)-1) if seq[n] == BAR and ZERO <= seq[n+1] < ZERO+8]
        gold = states[i].tolist()
        records.append({"id":hashlib.sha256(prefix[i].astype("<i2").tobytes()).hexdigest()[:24],
                        "final":finals[-1] if finals else None,"gold":gold[-1],"states":pred_states,
                        "trace":gold,"hops":hops[i].tolist(),"correct":bool(finals and finals[-1] == gold[-1]),
                        "exact_trace":pred_states == gold,"format_exact":seq == answer[i,:-1].tolist(),
                        "stopped":stopped,"length":len(seq)+int(stopped),"deep":int(deep[i])})
    metrics = {"count":count, "final":sum(r["correct"] for r in records),
               "exact_trace":sum(r["exact_trace"] for r in records),"has_final":sum(r["final"] is not None for r in records),
               "stopped":sum(r["stopped"] for r in records), "mean_length":float(np.mean([r["length"] for r in records])),
               "deep_fraction":sum(r["deep"] for r in records)/sum(r["length"] for r in records)}
    if not both:
        metrics["gold_history_transitions"] = {str(h):{"hits":int(teacher_hits[hops==h].sum()),"n":int((hops==h).sum())}
                                                for h in np.unique(hops)}
    return {"metrics":metrics, "items":records}


def main(a):
    out = ROOT / (("replay-" if a.replay else "") + f"{a.arm}-{a.seed}")
    net = model(a.arm, out / f"step-{a.step}.safetensors").to(device="cuda", dtype=torch.bfloat16).eval()
    routes = ["short"] if a.arm == "static21" else ["full"] if a.arm == "full36" else a.routes
    for split_name in a.splits:
        split = {"dev":DEV,"test":TEST}[split_name]
        for route in routes:
            result = {}
            dst = out / f"{split_name}-{a.step}-{route}.json"
            for rounds, density in CASES:
                result[f"{rounds}/{density}"] = evaluate(net, split, rounds, density, a.count, route)
            write_json(dst, {"arm":a.arm,"step":a.step,"route":route,"split":split_name,"device":torch.cuda.get_device_name(),
                             "cells":result})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["static21","full36","elastic"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--splits", nargs="+", default=["dev"])
    p.add_argument("--routes", nargs="+", default=["full","short","by-hop","matched"])
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
