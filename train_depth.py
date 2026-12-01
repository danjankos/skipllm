"""E5 progressive block distillation and E6 learned routing on Gemma 4 E2B-IT."""

import argparse
import gzip
import hashlib
import json
import math
import random
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from depth_study import Sample, matched_static, study_samples, summarize, token_metrics
from experiment import ROOT, cache_equal, runtime, write_json
from gemma_depth import GemmaDepth
from trained_depth import RiskRouter, SharedGroup


def corpus(args, tokenizer, *, distill_docs=None, data_root=None):
    data_root = data_root or args.materials / "data"
    c4 = min((data_root / "c4/en").glob("c4-train.*.json.gz"))
    chat = min((data_root / "ultrachat/data").glob("*.parquet"))
    counts = {
        "distill": 2 * (args.fade + 2 * args.hold) if distill_docs is None else distill_docs,
        "router": args.router_docs,
        "validation": 32,
    }
    per_source = sum((n + 1) // 2 for n in counts.values())
    pool = {name: [] for name in counts}
    sources = {}
    for source, path in (("c4", c4), ("ultrachat", chat)):
        rng = random.Random(args.seed)
        selected = []
        seen = set()
        with ExitStack() as stack:
            if source == "c4":
                handle = stack.enter_context(gzip.open(path, "rt"))
                rows = (json.loads(line)["text"] for line in handle)
            else:
                parquet = stack.enter_context(pq.ParquetFile(path))
                batches = parquet.iter_batches(batch_size=64, columns=["messages"])
                rows = (row["messages"] for batch in batches for row in batch.to_pylist())
            for index, row in enumerate(rows):
                if source == "c4":
                    ids = tokenizer.encode(row[:12000], add_special_tokens=True)
                else:
                    if len(row) < 2 or [m["role"] for m in row[:2]] != ["user", "assistant"]:
                        continue
                    prompt = tokenizer.apply_chat_template(
                        row[:1],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_dict=False,
                    )
                    completion = tokenizer.encode(row[1]["content"][:12000], add_special_tokens=False)
                    if len(completion) < 48:
                        continue
                    ids = prompt[-64:] + completion
                if len(ids) < 80:
                    continue
                start = rng.randrange(min(len(ids) - 80, 128) + 1) if source == "c4" else 0
                ids = ids[start : start + 128]
                signature = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
                if signature in seen:
                    continue
                seen.add(signature)
                selected.append(Sample(source, f"{index}:{start}", "", ids, len(ids) - 48))
                if len(selected) == per_source:
                    break
        if len(selected) < per_source:
            raise ValueError(f"Insufficient {source} documents")
        rng.shuffle(selected)
        for name, count in counts.items():
            take = (count + 1) // 2
            pool[name].extend(selected[:take])
            selected = selected[take:]
        with path.open("rb") as data:
            sources[source] = {
                "path": str(path.resolve()),
                "sha256": hashlib.file_digest(data, "sha256").hexdigest(),
            }
    for name, documents in pool.items():
        random.Random(args.seed + 1).shuffle(documents)
        pool[name] = documents[: counts[name]]
    return pool, sources


def inputs(group, sample):
    ids = torch.tensor([sample.ids], device=group.probe.device)
    return (
        group.probe.prepare(ids[:, :-1]),
        slice(sample.prompt_length - 1, None),
        ids[0, sample.prompt_length :],
    )


def teacher(group, prepared, score):
    hidden = group.teacher_hidden(prepared)
    logits = group.logits(prepared, hidden, score)
    return hidden, logits


def kl(logp, logits):
    return (logp.exp() * (logp - logits.float().log_softmax(-1))).sum(-1)


@torch.no_grad()
def validation(group, docs, block, stage, alpha, reference_logits=None):
    total = torch.zeros(3, device=group.probe.device)
    count = 0
    for sample in docs:
        prepared, score, targets = inputs(group, sample)
        if reference_logits is None:
            _, ref = teacher(group, prepared, score)
        else:
            ref = reference_logits(prepared, score)
        output = group.student_hidden(prepared, block, stage, alpha)
        logits = group.logits(prepared, output, score)
        delta_nll = F.cross_entropy(logits.float(), targets, reduction="sum") - F.cross_entropy(
            ref.float(), targets, reduction="sum"
        )
        total += torch.stack(
            (
                kl(ref.float().log_softmax(-1), logits).sum(),
                (logits.argmax(-1) == ref.argmax(-1)).sum(),
                delta_nll,
            )
        )
        count += targets.numel()
    return dict(zip(("kl", "agreement", "delta_target_nll"), (total / count).tolist(), strict=True))


def export_block(block):
    return {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16).clone() for k, v in block.state_dict().items()
    }


def distill(args, group, pool, initial_reference=None):
    device = group.probe.device
    block = group.new_student()
    optimizer = torch.optim.AdamW(block.parameters(), lr=args.lr, weight_decay=0, fused=device.type == "cuda")
    stages, states = [], []
    docs = iter(pool["distill"])
    initial = validation(
        group, pool["validation"][:2], group.frozen_student(export_block(block)), 1, 1.0, initial_reference
    )
    if initial["kl"] != 0 or initial["agreement"] != 1:
        raise RuntimeError(f"Student initialization differs from its reference path: {initial}")
    for stage in (1, 2):
        val_docs = pool["validation"]
        abrupt = validation(group, val_docs, group.native_student(), stage, 0.0)
        history = []
        prev_state = export_block(block)
        at_entry = validation(group, val_docs, group.frozen_student(prev_state), stage, 1.0)
        best, best_state = None, None
        steps = args.fade + 2 * args.hold
        for step in range(steps):
            phase = min(step / (args.fade - 1), 1.0)
            alpha = (1.0 + math.cos(math.pi * phase)) / 2.0 if args.schedule == "cosine" else 0.0
            sample = next(docs)
            with torch.no_grad():
                prepared, score, _ = inputs(group, sample)
                ref_hidden, ref = teacher(group, prepared, score)
                logp = ref.float().log_softmax(-1)
            optimizer.zero_grad(set_to_none=True)
            out = group.student_hidden(prepared, block, stage, alpha, train_master=True)
            student = group.logits(prepared, out, score)
            hidden_loss = (
                (out.float() - ref_hidden.float()).square().mean(-1)
                / ref_hidden.float().square().mean(-1).clamp_min(1e-6)
            ).mean()
            loss = kl(logp, student).mean() + hidden_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step + 1 in (args.fade // 2, args.fade, args.fade + args.hold, steps):
                state = export_block(block)
                metrics = validation(group, val_docs, group.frozen_student(state), stage, alpha)
                history.append({"step": step + 1, "alpha": alpha, **metrics})
                print(
                    f"E5 stage {stage} step {step + 1}, alpha={alpha:.3f}, validation={metrics}", flush=True
                )
                if step + 1 >= args.fade and alpha == 0 and (best is None or metrics["kl"] < best["kl"]):
                    best, best_state = metrics, state
        passed = best["kl"] < abrupt["kl"] and best["agreement"] >= abrupt["agreement"]
        stages.append(
            {
                "stage": stage,
                "faded_layer": group.fade_layers[stage - 1],
                "entry": at_entry,
                "abrupt": abrupt,
                "history": history,
                "selected": best,
                "improves_on_abrupt": passed,
            }
        )
        states.append(best_state)
        block.load_state_dict(best_state)
        if not passed:
            break
    return states, {
        "initial_parity": initial,
        "trainable_parameters": sum(p.numel() for p in block.parameters()),
        "stages": stages,
    }


@torch.no_grad()
def collect(group, student_blocks, docs, *, controls, stages=None):
    features, rows, sizes = [], [], []
    stages = list(range(1, len(student_blocks) + 1)) if stages is None else stages
    blocks = list(zip(stages, student_blocks, strict=True))
    names = ["full", *[f"stage_{stage}" for stage, _ in blocks]]
    if controls:
        names += ["abrupt", "late_single_30", "late_pair_30_32"]
    for sample in docs:
        prepared, score, targets = inputs(group, sample)
        _, ref = teacher(group, prepared, score)
        logp = ref.float().log_softmax(-1)
        labels = ref.argmax(-1)
        metrics = [token_metrics(ref, labels, logp, targets)]
        for stage, block in blocks:
            out = group.student_hidden(prepared, block, stage, 0.0)
            logits = group.logits(prepared, out, score)
            metrics.append(token_metrics(logits, labels, logp, targets))
        if controls:
            masks = [group.group[: stages[-1]], (30,), (30, 32)]
            for mask in masks:
                logits = group.probe.evaluate(prepared, mask, score)[0]
                metrics.append(token_metrics(logits, labels, logp, targets))
        features.append(prepared.hidden[0, score].cpu())
        rows.append(torch.stack(metrics).cpu())
        sizes.append(len(targets))
    return torch.cat(features), torch.cat(rows, dim=1).numpy(), names, sizes


def fit_router(group, features, labels):
    device = group.probe.device
    model = RiskRouter(features.shape[-1]).to(device)
    x = features.to(device)
    y = torch.from_numpy(np.log1p(labels)).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(8):
        for indices in torch.randperm(len(x), device=device).split(256):
            pred = model(x[indices])
            loss = F.mse_loss(pred, y[indices])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    return model.eval()


def analyze(router, stage, calibration, evaluation, device):
    cal_x, cal_v, names, _ = calibration
    x, v, _, _ = evaluation
    with torch.no_grad():
        threshold = float(torch.quantile(router(cal_x.to(device)), 0.5))
        scores = router(x.to(device)).cpu().numpy()
    short = scores <= threshold
    short_index = names.index(f"stage_{stage}")
    indices = np.where(short, short_index, 0)
    nll = v[0, :, 1].mean(dtype=np.float64)
    stages = [int(name.removeprefix("stage_")) for name in names if name.startswith("stage_")]
    depths = np.array([35, *[35 - i for i in stages], 35 - stage, 34, 33])
    result = summarize(v[indices, np.arange(len(x))], depths[indices], nll)
    static = matched_static(cal_v, v, depths, result["mean_layers"], names, nll)
    mix = short.mean() * v[short_index] + (1 - short.mean()) * v[0]
    return {
        "threshold": threshold,
        "short_fraction": float(short.mean()),
        "learned": result,
        "same_pair_static": summarize(mix, result["mean_layers"], nll),
        "best_matched_static": static,
        "fixed": {n: summarize(v[i], depths[i], nll) for i, n in enumerate(names)},
    }


@torch.inference_mode()
def live_check(group, block, router, threshold, samples, stage):
    probe = group.probe
    trace = []
    times = {"full": [], "learned": []}
    transitions, full_restores = 0, 0
    for sample in samples[:6]:
        ids = torch.tensor([sample.ids], device=probe.device)
        start = sample.prompt_length
        end = min(start + 24, len(sample.ids))

        def prefill(prompt=ids[:, :start]):
            return probe.forward(prompt).past_key_values

        cache, baseline, replay = prefill(), prefill(), prefill()
        last = False
        decisions = []
        with group.online(block, router, threshold, stage) as state:
            for pos in range(start, end):
                result = probe.forward(ids[:, pos : pos + 1], cache=cache)
                cache = result.past_key_values
                decisions.append((state["short"], result.logits.detach()))
        for pos, (short, actual) in enumerate(decisions, start):
            token = ids[:, pos : pos + 1]
            ref = probe.forward(token, cache=baseline)
            if short:
                with (
                    probe.skip_layers(group.group[:stage]),
                    patch.object(probe.layers[group.anchor], "forward", block.forward),
                ):
                    expected = probe.forward(token, cache=replay)
            else:
                expected = probe.forward(token, cache=replay)
                full_restores += int(last)
                if not torch.equal(actual, ref.logits):
                    raise RuntimeError("Full-depth logits failed to recover")
            if not torch.equal(actual, expected.logits):
                raise RuntimeError("Online route differs from independent fixed-path logits")
            baseline, replay = ref.past_key_values, expected.past_key_values
            transitions += int(last != short and pos > start)
            last = short
        if not cache_equal(cache, baseline):
            raise RuntimeError("Online routing changed the producer KV cache")
        trace.append({"sample": sample.identifier, "short": [flag for flag, _ in decisions]})
        for repeat in range(3):
            for mode in ("full", "learned") if repeat % 2 == 0 else ("learned", "full"):
                cache = prefill()
                context = (
                    group.online(block, router, threshold, stage) if mode == "learned" else nullcontext()
                )
                with context:
                    if probe.device.type == "cuda":
                        torch.cuda.synchronize(probe.device)
                    begin = perf_counter()
                    for pos in range(start, end):
                        cache = probe.forward(ids[:, pos : pos + 1], cache=cache).past_key_values
                    if probe.device.type == "cuda":
                        torch.cuda.synchronize(probe.device)
                    times[mode].append(1000 * (perf_counter() - begin) / (end - start))
    return {
        "fixed_path_logits_and_cache_equal": True,
        "transitions": transitions,
        "full_restores": full_restores,
        "trace": trace,
        "median_ms_per_token": {k: median(v) for k, v in times.items()},
        "paired_speedup": median(a / b for a, b in zip(times["full"], times["learned"], strict=True)),
        "paired_runs_ms_per_token": times,
    }


def manifest(samples):
    return [
        {
            "source": s.source,
            "id": s.identifier,
            "tokens": len(s.ids),
            "scored": len(s.ids) - s.prompt_length,
            "ids_sha256": hashlib.sha256(np.asarray(s.ids, dtype="<i4").tobytes()).hexdigest(),
        }
        for s in samples
    ]


def evaluate_router(group, blocks, stages, router_docs, cal, test, output):
    from safetensors.torch import save_file

    probe = group.probe
    accepted = stages[-1]
    print(f"E6 labels from {len(router_docs)} disjoint documents", flush=True)
    x, v, names, _ = collect(group, blocks, router_docs, controls=False, stages=stages)
    router = fit_router(group, x, v[names.index(f"stage_{accepted}"), :, 2])
    calibration = collect(group, blocks, cal, controls=True, stages=stages)
    evaluation = collect(group, blocks, test, controls=True, stages=stages)
    result = analyze(router, accepted, calibration, evaluation, probe.device)
    save_file(
        {k: v.cpu().contiguous() for k, v in router.state_dict().items()},
        str(output / "router.safetensors"),
    )
    result.update(
        {
            "stage": accepted,
            "router_parameters": sum(p.numel() for p in router.parameters()),
            "training_tokens": len(x),
            "calibration_tokens": len(calibration[0]),
            "evaluation_tokens": len(evaluation[0]),
        }
    )
    write_json(output / "e6.json", result)
    # Interleave domains for paired online verification and timing.
    by_source = [[s for s in test if s.source == name] for name in ("gsm8k", "humaneval")]
    paired = [s for pair in zip(*by_source, strict=True) for s in pair]
    result["online"] = live_check(group, blocks[-1], router, result["threshold"], paired, accepted)
    write_json(output / "e6.json", result)
    print(f"E5/E6 complete in {output}", flush=True)


def main():
    from safetensors.torch import load_file, save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Directory for this experiment")
    p.add_argument("--materials", type=Path, default=ROOT.parent / "moetodense")
    p.add_argument("--model", type=Path, default=ROOT / "models/gemma-4-E2B-it")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--schedule", choices=["cosine", "abrupt-control"], default="cosine")
    p.add_argument("--fade", type=int, default=256)
    p.add_argument("--hold", type=int, default=64)
    p.add_argument("--router-docs", type=int, default=384)
    p.add_argument("--samples-per-split", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.000025)
    p.add_argument("--seed", type=int, default=46201)
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()
    if min(args.fade, args.hold, args.router_docs, args.samples_per_split) < 2:
        p.error("Need at least two steps or documents per setting")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    probe, tokenizer = GemmaDepth.load(args.model, args.device, args.attention)
    probe.model.requires_grad_(False)
    group = SharedGroup(probe)
    pool, sources = corpus(args, tokenizer)
    previous = [
        json.loads((ROOT / "results" / f).read_text())["study"]
        for f in ("e1-e4-sdpa.json", "e1-e4-refined-sdpa.json")
    ]
    excluded = {(s["source"], s["id"]) for report in previous for s in report["samples"]}
    args.gsm8k, args.humaneval = [Path(previous[0]["sources"][s]["path"]) for s in ("gsm8k", "humaneval")]
    samples, bench_sources = study_samples(args, tokenizer, excluded)
    cal = [s for s in samples if s.split == "calibration"]
    test = [s for s in samples if s.split == "evaluation"]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "output"}
    registration = {
        "runtime": runtime(args, probe),
        "group": group.group,
        "anchor": group.anchor,
        "config": config,
        "sources": {**sources, **bench_sources},
        "documents": {k: manifest(v) for k, v in {**pool, "calibration": cal, "evaluation": test}.items()},
    }
    saved = args.output / "e5.json"
    if saved.exists():
        e5 = json.loads(saved.read_text())
        old = json.loads((args.output / "registration.json").read_text())
        old["config"].setdefault("schedule", "cosine")
        if any(
            old[k] != json.loads(json.dumps(registration[k]))
            for k in ("config", "documents", "sources", "group", "anchor")
        ):
            raise ValueError("Existing E5 run uses different inputs or settings")
        states = [
            load_file(str(args.output / f"skip-stage-{stage['stage']}.safetensors")) for stage in e5["stages"]
        ]
    else:
        write_json(args.output / "registration.json", registration)
        print(f"E5 layers {group.group}, {len(pool['distill'])} training documents", flush=True)
        states, e5 = distill(args, group, pool)
        for i, state in enumerate(states, 1):
            save_file(state, str(args.output / f"skip-stage-{i}.safetensors"))
        write_json(saved, e5)
    if not e5["stages"][-1]["improves_on_abrupt"]:
        print(
            "Endpoint failed the registered comparison. E6 diagnostics use the latest successful stage if available.",
            flush=True,
        )
    accepted = sum(row["improves_on_abrupt"] for row in e5["stages"])
    if accepted == 0:
        raise RuntimeError("No validated compressed stage for routing")
    blocks = [group.frozen_student(s) for s in states[:accepted]]
    if args.schedule == "abrupt-control":
        _, measured, names, _ = collect(group, blocks, test, controls=True)
        baseline = measured[0, :, 1].mean(dtype=np.float64)
        depths = [
            len(probe.layers),
            *[len(probe.layers) - i for i in range(1, accepted + 1)],
            len(probe.layers) - accepted,
            len(probe.layers) - 1,
            len(probe.layers) - 2,
        ]
        fixed = {name: summarize(measured[i], depths[i], baseline) for i, name in enumerate(names)}
        write_json(args.output / "comparison.json", {"evaluation_tokens": measured.shape[1], "fixed": fixed})
        print(f"Matched E5 control complete in {args.output}", flush=True)
        return
    evaluate_router(group, blocks, list(range(1, accepted + 1)), pool["router"], cal, test, args.output)


if __name__ == "__main__":
    main()
