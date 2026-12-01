"""Paired batch-one decode timing using the same cached token sequences in every mode."""

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from safetensors.torch import load_file

from adaptive29_data import RUN
from adaptive29_router import (
    WEIGHTS,
    BudgetPolicy,
    ConfidencePolicy,
    TieredPolicy,
    route,
)
from experiment import write_json
from fixed_depth import FRONT_LAYOUTS, LAYOUTS, FixedPath
from gemma_depth import GemmaDepth
from teacher_rollouts import digest
from trained_depth import RiskRouter


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    modes_group = p.add_mutually_exclusive_group()
    modes_group.add_argument(
        "--all-depths", action="store_true", help="Include fixed 32, quarter-budget and three-depth routing"
    )
    modes_group.add_argument("--whole-cycles", action="store_true", help="Time frozen whole-cycle removal masks")
    modes_group.add_argument("--three-cycles", action="store_true", help="Time trained 20/35 paths on identical token histories")
    args = p.parse_args()
    probe, _ = GemmaDepth.load(args.model, "cuda:0", "sdpa")
    study = RUN.parent / "three-cycles" if args.three_cycles else RUN
    router_dir = study / "selector" if args.three_cycles else RUN
    weights = study / "three15-tail-mixed/student.safetensors" if args.three_cycles else WEIGHTS
    layout = FRONT_LAYOUTS["three15-tail"] if args.three_cycles else LAYOUTS["late6"]
    group = FixedPath(probe,layout)
    blocks = group.frozen_student(load_file(str(weights)))
    settings = json.loads((router_dir / "router.json").read_text())
    assert (
        digest(weights) == settings["checkpoint_sha256"]
        and digest(router_dir / "router.safetensors") == settings["router_sha256"]
    )
    router = RiskRouter(probe.text.config.hidden_size).to(probe.device).eval()
    router.load_state_dict(load_file(str(router_dir / "router.safetensors")))
    rows = json.loads((RUN / "timing-inputs.json").read_text())
    modes = ["full35", "fixed29", "selector4", "selector6"]
    output = RUN / "latency.json"
    if args.three_cycles:
        modes = ["full35", "fixed20", "periodic4", "selector4", "periodic7", "selector7", "confidence"]
        output = study / "latency-forced.json"
    if args.all_depths:
        modes += ["static32", "selector2", "tiered"]
        output = RUN / "latency-all-depths.json"
    if args.whole_cycles:
        from whole_block import ARMS

        modes = ["full35", "fixed29", "zero25", "zero30", "mixedzero25", "mixedzero30"]
        output = RUN.parent / "whole-block/latency-frozen.json"
    rng = random.Random(82716)
    timings = {k: [] for k in modes}
    for row in [rows[0], *rows[1:], *reversed(rows[1:])]:
        warmup = row is rows[0]
        ids = torch.tensor([row["ids"]], device=probe.device)
        n = row["prompt_length"] - 1
        rounds = 16 if warmup else 64
        order = rng.sample(modes, len(modes))
        for mode in order:
            entry = probe.forward(ids[:, :n])
            cache = entry.past_key_values
            if mode == "full35":
                ctx = nullcontext()
            elif mode in ("fixed20", "fixed29"):
                ctx = group.fixed(blocks)
            elif mode == "confidence":
                ctx = route(group, blocks, ConfidencePolicy(router, settings["confidence"]["threshold"]))
            elif args.whole_cycles:
                ctx = ARMS[mode].apply(probe, blocks)
            elif mode == "static32":
                ctx = route(group, blocks, lambda h: 32)
            elif mode == "tiered":
                ctx = route(group, blocks, TieredPolicy(router, settings["thresholds"]))
            else:
                quota = int(mode[-1])
                net = None if mode.startswith("periodic") else router
                ctx = route(group, blocks, BudgetPolicy(net, settings["thresholds"][str(quota)], quota,
                                                         shallow=20 if args.three_cycles else 29))
            with ctx:
                torch.cuda.synchronize()
                before = perf_counter()
                for j in range(rounds):
                    out = probe.forward(ids[:, n + j : n + j + 1], cache=cache)
                    cache = out.past_key_values
                    out.logits.argmax(-1).item()
                torch.cuda.synchronize()
                ms = (perf_counter() - before) * 1000 / rounds
            if not warmup:
                timings[mode].append(ms)
    write_json(
        output,
        {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "decode_steps_per_run": 64,
            "nonwarmup_questions": 6,
            "description": "identical forced input tokens; synchronized greedy token read; prefill excluded",
            "paired_ms_per_token": timings,
            "median_ms_per_token": {k: median(v) for k, v in timings.items()},
            "median_paired_speedup_vs_full": {
                k: median(a / b for a, b in zip(timings["full35"], v, strict=True))
                for k, v in timings.items()
            },
        },
    )
    print("paired timing completed", flush=True)


if __name__ == "__main__":
    main()
