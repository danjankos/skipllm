"""Reproduce adaptive-depth experiments against a local Gemma 4 checkpoint."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch
import transformers

from gemma_depth import GemmaDepth


ROOT = Path(__file__).resolve().parent
PROMPT = (
    "A research notebook should record the input, the expected behavior, and the observed result. "
    "When a system processes a sequence of symbols, each new symbol may depend on earlier context. "
    "We repeat this passage to exercise attention across the sliding-window boundary. "
)


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def runtime(args, probe):
    device = probe.device
    weights = args.model / "model.safetensors"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "attention": args.attention, "dtype": str(probe.text.embed_tokens.weight.dtype),
        "checkpoint": str(args.model.resolve()), "weights_bytes": weights.stat().st_size,
        "config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "fixed_layers": probe.shared[0], "shared_layers": list(probe.shared),
        "kv_donors": probe.donors, "sliding_window": probe.text.config.sliding_window,
    }


def cache_equal(a, b):
    return len(a.layers) == len(b.layers) and all(
        left.get_seq_length() == right.get_seq_length()
        and torch.equal(left.keys, right.keys) and torch.equal(left.values, right.values)
        for left, right in zip(a.layers, b.layers, strict=True)
    )


def shared_equal(a, b):
    return a.keys() == b.keys() and all(
        torch.equal(a[name][0], b[name][0]) and torch.equal(a[name][1], b[name][1]) for name in a
    )


def e0_case(probe, ids, prefill, prefill_skipped, schedule):
    baseline = probe.forward(ids[:, :prefill])
    varied = probe.forward(ids[:, :prefill], skipped=prefill_skipped)
    trace = []

    def compare(pos, query_tokens, skipped):
        delta = (baseline.logits.float() - varied.logits.float()).abs()
        trace.append({
            "position": pos, "query_tokens": query_tokens,
            "skipped": list(skipped), "max_abs_logit_delta": delta.max().item(),
            "top1_equal": torch.equal(baseline.logits.argmax(-1), varied.logits.argmax(-1)),
            "cache_equal": cache_equal(baseline.past_key_values, varied.past_key_values),
            "shared_kv_equal": shared_equal(baseline.shared_kv_states, varied.shared_kv_states),
            "cache_length": varied.past_key_values.get_seq_length(),
            "stored_swa_tokens": varied.past_key_values.layers[probe.donors["sliding_attention"]].keys.shape[-2],
            "shared_swa_keys": varied.shared_kv_states["sliding_attention"][0].shape[-2],
        })

    compare(prefill - 1, prefill, prefill_skipped)
    for pos, skipped in enumerate(schedule, start=prefill):
        token = ids[:, pos:pos + 1]
        baseline = probe.forward(token, cache=baseline.past_key_values)
        varied = probe.forward(token, skipped=skipped, cache=varied.past_key_values)
        compare(pos, 1, skipped)

    restored = [row for row in trace[1:] if not row["skipped"]]
    passed = (
        all(row["cache_equal"] and row["shared_kv_equal"] for row in trace)
        and all(row["max_abs_logit_delta"] == 0 for row in restored)
        and any(row["max_abs_logit_delta"] > 0 for row in trace if row["skipped"])
    )
    return {"prefill_tokens": prefill, "passed": passed, "trace": trace}


def experiment_e0(probe, tokenizer):
    window = probe.text.config.sliding_window
    lengths = (34, window - 4, window * 2 + 8)
    ids = tokenizer(PROMPT * 60, return_tensors="pt").input_ids.to(probe.device)
    full, none = (), probe.shared
    schedule = (none[-10:], none, full, none[::2], none[-5:], none, full, none[1::2], full)
    if ids.shape[1] < max(lengths) + len(schedule):
        raise RuntimeError("E0 input is shorter than the registered test lengths")
    cases = [e0_case(probe, ids, length, none if i != 1 else full, schedule) for i, length in enumerate(lengths)]
    return {"passed": all(case["passed"] for case in cases), "cases": cases}


def experiment_latency(args, probe, tokenizer, runtime_info):
    payload = json.loads(args.study_report.read_text())
    for key in ("config_sha256", "attention", "dtype", "transformers"):
        if payload["runtime"][key] != runtime_info[key]:
            raise ValueError(f"Study report does not match the latency run's {key}")
    registered = payload["study"]["masks"]
    routes = {name: registered[name] for name in ("full", "ranked_2", "ranked_4", "tail_4")}
    ids = tokenizer(PROMPT * 60, return_tensors="pt").input_ids.to(probe.device)
    lengths = (128, 512, 1024)
    warmup = 8
    if ids.shape[1] < max(lengths) + args.steps + warmup:
        raise ValueError("Not enough fixed input tokens for latency measurement")

    def sync():
        if probe.device.type == "cuda":
            torch.cuda.synchronize(probe.device)

    timings = []
    for length in lengths:
        samples = {name: [] for name in routes}
        for repeat in range(args.repeats):
            ordered = list(routes)
            ordered = ordered[repeat % len(ordered):] + ordered[:repeat % len(ordered)]
            for name in ordered:
                # Identical full prefill and warmup for all routes. Count only decode.
                cache = probe.forward(ids[:, :length - warmup]).past_key_values
                for pos in range(length - warmup, length):
                    cache = probe.forward(ids[:, pos:pos + 1], cache=cache).past_key_values
                with probe.skip_layers(routes[name]):
                    sync()
                    begin = perf_counter()
                    for pos in range(length, length + args.steps):
                        cache = probe.forward(ids[:, pos:pos + 1], cache=cache).past_key_values
                    sync()
                    samples[name].append(1000 * (perf_counter() - begin) / args.steps)
        timings.append({
            "context_at_start": length,
            "routes": {
                name: {
                    "skipped": skipped, "milliseconds_per_token": median(samples[name]),
                    "median_paired_speedup": median(a / b for a, b in zip(samples["full"], samples[name], strict=True)),
                    "repeats_ms_per_token": samples[name],
                }
                for name, skipped in routes.items()
            },
        })
        print(f"Timed decode at {length} context tokens", flush=True)
    return {"batch_size": 1, "warmup_tokens": warmup, "decode_tokens": args.steps, "timings": timings,
            "study_report": str(args.study_report.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/gemma-4-E2B-it")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--output", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="experiment", required=True)
    subcommands.add_parser("e0", help="Verify cache and logit invariance with token-by-token schedules")
    study = subcommands.add_parser("study", help="Run teacher-forced E1–E4 on cached benchmark splits")
    study.add_argument("--gsm8k", type=Path, required=True, help="GSM8K test Arrow file")
    study.add_argument("--humaneval", type=Path, required=True, help="HumanEval test Arrow file")
    study.add_argument("--seed", type=int, default=20261126)
    study.add_argument("--samples-per-split", type=int, default=16)
    study.add_argument("--max-tokens", type=int, default=256)
    study.add_argument("--screening-report", type=Path, help="Rank layers by a prior calibration split and exclude its samples")
    latency = subcommands.add_parser("latency", help="Time fixed-route, batch-1 decode with native caching")
    latency.add_argument("--study-report", type=Path, required=True, help="Refined study report defining the masks")
    latency.add_argument("--steps", type=int, default=32)
    latency.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.experiment == "study" and (args.samples_per_split < 1 or args.max_tokens < 17):
        parser.error("study needs positive sample count and space for at least 17 tokens")
    if args.experiment == "latency" and (args.steps < 1 or args.repeats < 1):
        parser.error("latency needs a positive number of steps and repeats")

    with torch.inference_mode():
        probe, tokenizer = GemmaDepth.load(args.model, args.device, args.attention)
        report = {"runtime": runtime(args, probe)}
        if args.experiment == "e0":
            report["e0"] = experiment_e0(probe, tokenizer)
        elif args.experiment == "study":
            from depth_study import experiment_study

            report["study"] = experiment_study(args, probe, tokenizer, report["runtime"])
        else:
            report["latency"] = experiment_latency(args, probe, tokenizer, report["runtime"])
        write_json(args.output, report)
        if args.experiment == "e0":
            print(f"{args.output}: E0 {'PASS' if report['e0']['passed'] else 'FAIL'}", flush=True)
            if not report["e0"]["passed"]:
                raise SystemExit(1)
        else:
            print(f"{args.output}: {args.experiment} complete", flush=True)


if __name__ == "__main__":
    main()
