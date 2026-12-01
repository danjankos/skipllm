"""Teacher-forced single-layer, fixed-mask, oracle, and confidence experiments."""

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re

import numpy as np
import torch


METRICS = ("agreement", "target_nll", "kl_from_full", "top1_margin", "target_top1")
SKIP_COUNTS = (2, 4, 6, 8, 10)
KL_LIMITS = (0.01, 0.05, 0.10)


@dataclass
class Sample:
    source: str
    identifier: str
    split: str
    ids: list[int]
    prompt_length: int


def read_rows(path):
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as data:
        return pa.ipc.open_stream(data).read_all().to_pylist()


def study_samples(args, tokenizer, excluded):
    sources = {"gsm8k": args.gsm8k, "humaneval": args.humaneval}
    samples = []
    for source, path in sources.items():
        rows = read_rows(path)
        indices = list(range(len(rows)))
        random.Random(args.seed).shuffle(indices)
        selected = 0
        for index in indices:
            row = rows[index]
            if source == "gsm8k":
                question = [{"role": "user", "content": row["question"]}]
                prompt = tokenizer.apply_chat_template(
                    question, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                    return_dict=False,
                )
                answer = re.sub(r"<<.*?>>", "", row["answer"]).replace("\n#### ", "\nThe answer is ")
                identifier = str(index)
            else:
                prompt = tokenizer.encode(row["prompt"], add_special_tokens=True)
                answer = row["canonical_solution"]
                identifier = row["task_id"]
            if (source, identifier) in excluded:
                continue
            completion = tokenizer.encode(answer, add_special_tokens=False)
            if len(completion) < 16 or len(prompt) + len(completion) > args.max_tokens:
                continue
            split = "calibration" if selected < args.samples_per_split else "evaluation"
            samples.append(Sample(source, identifier, split, prompt + completion, len(prompt)))
            selected += 1
            if selected == 2 * args.samples_per_split:
                break
        if selected != 2 * args.samples_per_split:
            raise ValueError(f"{source} supplied only {selected} usable examples")
    identity = {
        key: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for key, path in sources.items()
    }
    return samples, identity


def masks_for(shared, sensitivity_order=()):
    count = len(shared)
    if count < max(SKIP_COUNTS):
        raise ValueError("Depth study needs at least 10 KV-sharing layers")
    masks = {"full": ()}
    masks.update({f"tail_{k}": shared[-k:] for k in range(1, count + 1)})
    masks.update({f"single_{i}": (i,) for i in shared if i != shared[-1]})
    for k in SKIP_COUNTS:
        start = (count - k) // 2
        masks[f"middle_{k}"] = shared[start:start + k]
        masks[f"spaced_{k}"] = tuple(shared[round(i * (count - 1) / (k - 1))] for i in range(k))
    if sensitivity_order:
        for k in (2, 3, 4, 5, 6, 8, 10):
            masks[f"ranked_{k}"] = tuple(sorted(sensitivity_order[:k]))
        for left, right in combinations(sorted(sensitivity_order[:5]), 2):
            mask = (left, right)
            if mask not in masks.values():
                masks[f"pair_{left}_{right}"] = mask
    return masks


def read_screening_report(path, study_runtime):
    payload = json.loads(path.read_text())
    runtime = payload["runtime"]
    for key in ("config_sha256", "attention", "dtype", "transformers"):
        if runtime[key] != study_runtime[key]:
            raise ValueError(f"Screening report does not match the current {key}")
    study = payload["study"]
    excluded = {(sample["source"], sample["id"]) for sample in study["samples"]}
    ranges = [np.arange(*sample["token_range"]) for sample in study["samples"] if sample["split"] == "calibration"]
    calibration = np.concatenate(ranges)
    with np.load(path.parent / study["raw_token_metrics"]) as raw:
        values = raw["values"]
        ranked = sorted(
            (values[j, calibration, 2].mean(dtype=np.float64), mask[0])
            for j, name in enumerate(raw["routes"])
            if len(mask := study["masks"][name]) == 1
        )
    return excluded, [index for _, index in ranked], study["sources"]


def token_metrics(logits, reference, reference_logp, targets):
    top1 = logits.argmax(dim=-1)
    scores = logits.float()
    values = scores.topk(2, dim=-1).values
    logp = scores.log_softmax(dim=-1)
    nll = -logp.gather(-1, targets[:, None]).squeeze(-1)
    kl = (reference_logp.exp() * (reference_logp - logp)).sum(-1).clamp_min_(0)
    return torch.stack((top1 == reference, nll, kl, values[:, 0] - values[:, 1], top1 == targets), dim=-1)


def measure_sample(probe, sample, masks, verify_native):
    ids = torch.tensor([sample.ids], device=probe.device)
    prepared = probe.prepare(ids[:, :-1])
    targets = ids[0, sample.prompt_length:]
    score = slice(sample.prompt_length - 1, None)
    hidden = prepared.hidden
    checkpoints = [hidden[0, score]]
    for index in probe.shared:
        hidden = probe.run_layer(prepared, hidden, index)
        checkpoints.append(hidden[0, score])

    full = probe.project(checkpoints[-1][None, :, :])[0]
    native_delta = None
    if verify_native:
        native = probe.forward(ids[:, :-1], logits_to_keep=len(targets)).logits[0]
        native_delta = (full.float() - native.float()).abs().max().item()
        if not torch.equal(full, native):
            raise RuntimeError(f"Shared-prefix runner differs from the native full path: {native_delta}")
    reference = full.argmax(-1)
    reference_logp = full.float().log_softmax(dim=-1)

    metrics = []
    for name, skipped in masks.items():
        if not skipped:
            logits = full
        elif name.startswith("tail_"):
            logits = probe.project(checkpoints[-1 - len(skipped)][None, :, :])[0]
        else:
            logits = probe.evaluate(prepared, skipped, score)[0]
        metrics.append(token_metrics(logits, reference, reference_logp, targets))
    return torch.stack(metrics).cpu().numpy(), native_delta


def summarize(array, layers, full_nll):
    agreement, nll, kl, _, accuracy = array.mean(axis=0, dtype=np.float64)
    return {
        "mean_layers": float(np.mean(layers)), "agreement": float(agreement),
        "target_nll": float(nll), "delta_target_nll": float(nll - full_nll),
        "kl_from_full": float(kl), "target_top1": float(accuracy),
    }


def matched_static(calibration, evaluation, depths, target_depth, names, full_nll):
    """Choose a token-independent pair by calibration KL, at a fixed mean depth."""
    cal_kl = calibration[:, :, 2].mean(axis=1, dtype=np.float64)
    choices = []
    for low, low_depth in enumerate(depths):
        if low_depth > target_depth:
            continue
        for high, high_depth in enumerate(depths):
            if high_depth < target_depth or (low_depth == high_depth and low != high):
                continue
            weight = (target_depth - low_depth) / (high_depth - low_depth) if high_depth > low_depth else 0
            choices.append(((1 - weight) * cal_kl[low] + weight * cal_kl[high], low, high, weight))
    _, low, high, weight = min(choices)
    mixed = (1 - weight) * evaluation[low] + weight * evaluation[high]
    result = summarize(mixed, target_depth, full_nll)
    result["routes"] = [{"path": names[low], "fraction": float(1 - weight)}]
    if weight:
        result["routes"].append({"path": names[high], "fraction": float(weight)})
    return result


def summarize_study(values, manifest, masks, total_layers):
    names = list(masks)
    depths = np.array([total_layers - len(mask) for mask in masks.values()])
    if not np.all(values[0, :, 0] == 1) or not np.all(values[0, :, 2] == 0):
        raise RuntimeError("Full path must have perfect self-agreement and zero KL")
    eval_tokens = np.zeros(values.shape[1], dtype=bool)
    source_tokens = {}
    for item in manifest:
        start, stop = item["token_range"]
        source = source_tokens.setdefault(item["source"], np.zeros_like(eval_tokens))
        source[start:stop] = True
        eval_tokens[start:stop] = item["split"] == "evaluation"
    calibration = values[:, ~eval_tokens]
    evaluation = values[:, eval_tokens]
    full_nll = evaluation[0, :, 1].mean(dtype=np.float64)
    fixed = {name: summarize(evaluation[j], depths[j], full_nll) for j, name in enumerate(names)}

    ablations = {mask[0]: fixed[name] for name, mask in masks.items() if len(mask) == 1}
    e2 = {name: stats for name, stats in fixed.items()
          if name.rsplit("_", 1)[0] in ("tail", "middle", "spaced") and len(masks[name]) in SKIP_COUNTS}
    refinements = {name: stats for name, stats in fixed.items() if name.startswith(("ranked_", "pair_"))}

    # Ascending cost, then per-token KL as a deterministic tie-break among eligible routes.
    token = np.arange(evaluation.shape[1])
    oracle = {}
    kl = evaluation[:, :, 2]
    tie_break = kl / (1 + kl)
    oracle_conditions = [(None, None), *((limit, None) for limit in KL_LIMITS), (0.05, 0.10)]
    for limit, nll_limit in oracle_conditions:
        eligible = evaluation[:, :, 0].astype(bool)
        if limit is not None:
            eligible &= kl <= limit
        if nll_limit is not None:
            eligible &= evaluation[:, :, 1] - evaluation[0, :, 1] <= nll_limit
        chosen = np.where(eligible, depths[:, None] + 0.5 * tie_break, np.inf).argmin(axis=0)
        picks = evaluation[chosen, token]
        chosen_depths = depths[chosen]
        key = "top1" if limit is None else f"top1_kl_{limit:.2f}"
        if nll_limit is not None:
            key += f"_nll_increase_{nll_limit:.2f}"
        oracle[key] = {
            **summarize(picks, chosen_depths, full_nll),
            "token_depth_histogram": {int(k): int(v) for k, v in zip(*np.unique(chosen_depths, return_counts=True))},
            "by_source": {
                source: summarize(picks[mask[eval_tokens]], chosen_depths[mask[eval_tokens]],
                                  evaluation[0, mask[eval_tokens], 1].mean(dtype=np.float64))
                for source, mask in source_tokens.items()
            },
            "matched_static": matched_static(calibration, evaluation, depths, chosen_depths.mean(), names, full_nll),
        }

    # Nested tail truncation lets a token continue from the exact same hidden state.
    # The threshold is chosen on disjoint examples. Full-vocabulary head cost is extra on continuation.
    confidence = {}
    for k in (4, 8):
        route = f"tail_{k}"
        shallow = names.index(route)
        threshold = np.median(calibration[shallow, :, 3])
        chosen = np.where(evaluation[shallow, :, 3] >= threshold, shallow, 0)
        mean_depth = depths[chosen].mean()
        confidence[route] = {
            **summarize(evaluation[chosen, token], depths[chosen], full_nll),
            "calibration_margin_threshold": float(threshold),
            "extra_head_fraction": float(np.mean(chosen == 0)),
            "matched_static": matched_static(calibration, evaluation, depths, mean_depth, names, full_nll),
        }

    return {
        "evaluation_tokens": int(eval_tokens.sum()), "calibration_tokens": int((~eval_tokens).sum()),
        "full": fixed["full"], "e1_single_layer": dict(sorted(ablations.items())),
        "e2_fixed_masks": e2, "e2_calibrated_masks": refinements,
        "e3_oracle": oracle, "e4_confidence": confidence, "fixed_routes": fixed,
    }


def experiment_study(args, probe, tokenizer, runtime):
    excluded, sensitivity_order = set(), ()
    if args.screening_report is not None:
        excluded, sensitivity_order, screening_sources = read_screening_report(args.screening_report, runtime)
        if set(sensitivity_order) != set(probe.shared):
            raise ValueError("Screening report does not cover all KV-sharing layers")
    masks = masks_for(probe.shared, sensitivity_order)
    samples, source_identity = study_samples(args, tokenizer, excluded)
    if args.screening_report is not None and any(
        info["sha256"] != screening_sources[name]["sha256"] for name, info in source_identity.items()
    ):
        raise ValueError("Screening report must use the same datasets for document-level exclusion")
    outputs, manifest, parity = [], [], {}
    start = 0
    for index, sample in enumerate(samples, 1):
        values, native_delta = measure_sample(probe, sample, masks, verify_native=sample.source not in parity)
        if native_delta is not None:
            parity[sample.source] = native_delta
        stop = start + values.shape[1]
        manifest.append({
            "source": sample.source, "id": sample.identifier, "split": sample.split,
            "input_tokens": len(sample.ids), "prompt_tokens": sample.prompt_length, "token_range": [start, stop],
            "token_ids_sha256": hashlib.sha256(np.asarray(sample.ids, dtype="<i4").tobytes()).hexdigest(),
        })
        outputs.append(values)
        start = stop
        if index % args.samples_per_split == 0:
            print(f"Measured {index}/{len(samples)} examples ({start} completion tokens)", flush=True)

    values = np.concatenate(outputs, axis=1)
    if not np.isfinite(values).all():
        raise RuntimeError("The study produced non-finite metrics")
    result = summarize_study(values, manifest, masks, len(probe.layers))
    raw = Path(args.output).with_suffix(".npz")
    raw.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw, values=values, routes=list(masks), metrics=METRICS)
    return {
        "seed": args.seed, "max_tokens": args.max_tokens, "sources": source_identity,
        "screening_report": str(args.screening_report.resolve()) if args.screening_report else None,
        "sensitivity_order": list(sensitivity_order),
        "samples": manifest, "native_full_max_abs_logit_delta": parity, "masks": masks,
        "raw_token_metrics": raw.name, **result,
    }
