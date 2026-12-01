"""Interleave batch-1 report paths and replay their routes on wide surrogate models."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_selector import Probe
from native_reader_model import ReaderLM, Shape
from native_reader_pointer import write_json
from native_reader_route_eval import generate


def load_report(run, arm, seed):
    step = json.loads((run / "done.json").read_text())["step"]
    net = narrow_factory(1.)(arm, seed)
    net.load_state_dict(load_file(str(run / f"step-{step}.safetensors")))
    return net.to(device="cuda", dtype=torch.bfloat16).eval()


def lock_cut(run, min_short, *, selector_dir="selector"):
    report = json.loads((run / selector_dir / "report.json").read_text())
    dev = report["dev/heldout"]
    thresholds = report["calibration"]["thresholds"]
    candidates = [
        (name, threshold, dev[f"selector_{name}"]["exact"],
         1. - dev[f"selector_{name}"]["deep_fraction"])
        for name, threshold in thresholds.items()
    ]
    eligible = [row for row in candidates if row[3] >= min_short]
    if eligible:
        pick = max(eligible, key=lambda row: (row[2], row[3]))
    else:
        pick = max(candidates, key=lambda row: (row[3], row[2]))
    return dict(name=pick[0], threshold=pick[1], dev_exact=pick[2], dev_short=pick[3],
                min_short=min_short, meets_floor=bool(eligible))


def end_at_eos(row):
    eos = np.flatnonzero(row == cap.EOS)
    return row[:eos[0]+1] if eos.size else row


@torch.inference_mode()
def narrow(a):
    dyn.configure(a.entities, "multicopy", a.seed)
    db = cap.fact_table(a.entities, a.seed)
    ids, _ = dyn.report_cases(db, "test", 256, dyn.HELD_OUT)
    rng = np.random.default_rng(46301)
    cases = rng.choice(len(ids), a.cases, replace=False)
    selector_dir = "selector" if a.selector_target == "kl" else f"selector-{a.selector_target}"
    cut = lock_cut(a.dynamic, a.min_short, selector_dir=selector_dir)
    probe = Probe(cap.SHAPE.width).cuda().eval()
    probe.load_state_dict(load_file(str(a.dynamic / selector_dir / "probe.safetensors")))
    paths = {
        "fixed26": (load_report(a.fixed26, "static26", a.seed), dict(skipped=10)),
        "fixed36": (load_report(a.fixed36, "full36", a.seed), {}),
        "selector": (load_report(a.dynamic, "full36", a.seed), dict(probe=probe, threshold=cut["threshold"])),
    }
    limit = ids.shape[1] - cap.PREFIX + 4
    for net, opts in paths.values():
        generate(net, ids[:1, :cap.PREFIX], limit, **opts)
    measurements, trace = [], []
    for rep in range(a.repeats):
        for index in rng.permutation(cases):
            prompt = ids[index:index+1, :cap.PREFIX]
            gold = ids[index, cap.PREFIX:]
            for key in rng.permutation(list(paths)):
                net, opts = paths[key]
                torch.cuda.synchronize()
                start = time.perf_counter()
                output, routes = generate(net, prompt, limit, **opts)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000.
                tokens = end_at_eos(output[0])
                short = routes[0, :len(tokens)]
                row = dict(id=int(index), repeat=rep, arm=str(key), ms=ms,
                           tokens=len(tokens), exact=bool(np.array_equal(tokens, gold)),
                           short_steps=int(short.sum()))
                if rep == 0:
                    phases = {}
                    check, check_routes = generate(net, prompt, limit, phases=phases, **opts)
                    if not (np.array_equal(output, check) and np.array_equal(routes, check_routes)):
                        raise RuntimeError("Phase instrumentation changed the result")
                    row.update(phases)
                    if key == "selector":
                        trace.append(dict(id=int(index), prompt=prompt[0].tolist(),
                                          tokens=tokens.tolist(), short=short.tolist()))
                measurements.append(row)
    med = {name: median(row["ms"] for row in measurements if row["arm"] == name) for name in paths}
    write_json(a.out, dict(seed=a.seed, device=torch.cuda.get_device_name(), cut=cut, selector_target=a.selector_target,
                           median_ms=med, records=measurements, trace=trace))
    print("batch-1 median ms", med, "locked cut", cut, flush=True)


def replay_request(net, row, arm):
    prompt = torch.as_tensor([row["prompt"]], device="cuda")
    tokens = torch.as_tensor([row["tokens"]], device="cuda")
    ctx, count = prompt.shape[1], tokens.shape[1]
    cache = net.allocate(1, ctx + count)
    short, fixed = net.s.middle(15), net.s.middle(10)
    ids = prompt
    for t, route in enumerate(row["short"]):
        skipped = fixed if arm == "fixed26" else short if arm == "replay" and route else ()
        pos = 0 if t == 0 else ctx + t - 1
        logits = net(ids, skipped, cache, pos, last=True, last_reader_only=True)
        logits[0, 0].argmax().item()
        ids = tokens[:, t:t+1]


@torch.inference_mode()
def wide(a):
    trace = json.loads(a.trace.read_text())["trace"]
    torch.manual_seed(168)
    shape = Shape(a.width, a.width//128, a.width//512, vocab=32768)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            net = ReaderLM(shape, shared=True).eval()
    finally:
        torch.set_default_dtype(previous_dtype)
    rng = np.random.default_rng(87241)
    arms = ("fixed26", "full36", "replay")
    for arm in arms:
        replay_request(net, trace[0], arm)
    records = []
    for rep in range(a.repeats):
        for i in rng.permutation(len(trace)):
            row = trace[i]
            for arm in rng.permutation(arms):
                torch.cuda.synchronize()
                start = time.perf_counter()
                replay_request(net, row, arm)
                torch.cuda.synchronize()
                records.append(dict(id=row["id"], repeat=rep, arm=str(arm), tokens=len(row["tokens"]),
                                    ms=(time.perf_counter() - start) * 1000.))
    med = {arm: median(row["ms"] for row in records if row["arm"] == arm) for arm in arms}
    write_json(a.out, dict(width=a.width, device=torch.cuda.get_device_name(), median_ms=med, records=records,
                           protocol="Recorded prompt, tokens and hard routes. BF16 random weights. No live gate."))
    print(a.width, "replay median ms", med, flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_subparsers(required=True)
    real = variants.add_parser("narrow")
    real.add_argument("--fixed26", type=Path, required=True)
    real.add_argument("--fixed36", type=Path, required=True)
    real.add_argument("--dynamic", type=Path, required=True)
    real.add_argument("--selector-target", choices=("kl", "ce-gain", "deep-correct"), default="kl")
    real.add_argument("--entities", type=int, required=True)
    real.add_argument("--seed", type=int, required=True)
    real.add_argument("--cases", type=int, default=32)
    real.add_argument("--min-short", type=float, default=.78)
    real.add_argument("--repeats", type=int, default=2)
    real.add_argument("--out", type=Path, required=True)
    real.set_defaults(run=narrow)
    playback = variants.add_parser("wide")
    playback.add_argument("--width", type=int, choices=(4096, 5120), required=True)
    playback.add_argument("--trace", type=Path, required=True)
    playback.add_argument("--repeats", type=int, default=2)
    playback.add_argument("--out", type=Path, required=True)
    playback.set_defaults(run=wide)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.run(args)
