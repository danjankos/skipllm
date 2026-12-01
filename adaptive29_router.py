"""Fit a causal depth selector from frozen Gemma paths on GSM8K training contexts."""

import random
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from adaptive29_data import RUN
from experiment import cache_equal, shared_equal, write_json
from fixed_depth import FRONT_LAYOUTS, LAYOUTS, FixedPath
from front_three_data import MODEL
from front_three_data import RUN as PARENT
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl, write_jsonl
from trained_depth import RiskRouter

WEIGHTS = PARENT / "late6-mixed/student.safetensors"
SEED = 82713


@contextmanager
def route(group, blocks, policy):
    """Decide before the first modified layer, then execute the selected path."""
    first = min(set(group.wave) | set(group.layout.students))
    state = {"depth": None}
    with ExitStack() as stack:
        for idx in sorted(set(group.wave) | set(group.layout.students)):
            layer = group.probe.layers[idx]
            original = layer.forward

            def dispatch(h, *args, idx=idx, original=original, **kwargs):
                if idx == first:
                    if h.shape[:2] != (1, 1):
                        raise ValueError("Expected a single cached decode token")
                    state["depth"] = policy(h)
                deep = state["depth"]
                if deep == 35 or (deep == 32 and idx < 30):
                    return original(h, *args, **kwargs)
                if idx in group.wave:
                    return h
                return blocks[str(idx)](h, *args, **kwargs)

            stack.enter_context(patch.object(layer, "forward", dispatch))
        yield state


class BudgetPolicy:
    def __init__(self, model, threshold, quota, phase=0, shallow=29):
        self.shallow = shallow
        self.model, self.threshold, self.quota = model, threshold, quota
        self.step, self.spent, self.phase = 0, 0, phase

    def __call__(self, h):
        slot = self.step % 8
        if slot == 0:
            self.spent = 0
        if self.model is None:
            t = self.step + self.phase
            deep = (t + 1) * self.quota // 8 > t * self.quota // 8
        elif self.spent == self.quota:
            deep = False
        elif 8 - slot == self.quota - self.spent:
            deep = True
        else:
            deep = bool((self.model(h).squeeze() >= self.threshold).item())
        self.step += 1
        self.spent += int(deep)
        return 35 if deep else self.shallow


class ConfidencePolicy:
    """Use the shallow path only for calibrated low-disagreement inputs."""

    def __init__(self, model, threshold, shallow=20):
        self.model, self.threshold, self.shallow = model, threshold, shallow

    def __call__(self, h):
        if self.threshold is None:
            return 35
        return self.shallow if self.model(h).item() <= self.threshold else 35


def confidence_cutoff(scores, labels):
    ordered, indices = scores.sort()
    counts = torch.arange(1, len(scores) + 1, device=scores.device)
    error = labels[indices].cumsum(0) / counts
    # Evaluate only boundaries between distinct scores to keep the measured coverage.
    distinct = torch.cat((ordered[:-1] != ordered[1:], ordered.new_ones(1).bool()))
    valid = ((counts >= 64) & (counts <= len(scores) // 8) & (error <= .02) & distinct).nonzero()
    if not len(valid):
        return {"threshold": None, "positions": 0, "disagreement": None}
    i = valid[-1].item()
    return {"threshold": ordered[i].item(), "positions": i + 1, "disagreement": error[i].item()}


class TieredPolicy:
    """Allocate two shallow, four intermediate and two full steps per eight-token window."""

    periodic = (32, 29, 32, 35, 32, 29, 32, 35)

    def __init__(self, model, thresholds, phase=0):
        self.model, self.thresholds, self.phase = model, thresholds, phase
        self.step = 0
        self.remaining = {}

    def __call__(self, h):
        slot = self.step % 8
        self.step += 1
        if self.model is None:
            return self.periodic[(slot + self.phase) % 8]
        if slot == 0:
            self.remaining = {29: 2, 32: 4, 35: 2}
        if len(self.remaining) == 1:
            depth = next(iter(self.remaining))
        else:
            score = self.model(h).item()
            if score < self.thresholds["6"]:
                preference = (29, 32, 35)
            elif score >= self.thresholds["2"]:
                preference = (35, 32, 29)
            elif score < self.thresholds["4"]:
                preference = (32, 29, 35)
            else:
                preference = (32, 35, 29)
            depth = next(d for d in preference if d in self.remaining)
        self.remaining[depth] -= 1
        if self.remaining[depth] == 0:
            del self.remaining[depth]
        return depth


@torch.no_grad()
def cached_check(probe, group, blocks, ids):
    result = []
    shallow = len(probe.layers) - len(group.wave)
    for prefix in (16, 510):
        seq = torch.tensor([((ids * ((prefix + 16) // len(ids) + 1))[: prefix + 12])], device=probe.device)
        base = probe.forward(seq[:, :prefix])
        varied = probe.forward(seq[:, :prefix])
        full_history = probe.forward(seq[:, :prefix])
        depths = [29, 35, 32, 29, 35, 29, 35, 29, 29, 35, 32, 35]
        if shallow != 29:
            depths = [shallow if d in (29, 32) else d for d in depths]
        for j, depth in enumerate(depths):
            token = seq[:, prefix + j : prefix + j + 1]
            with route(group, blocks, lambda h, depth=depth: depth):
                varied = probe.forward(token, cache=varied.past_key_values)
            full_history = probe.forward(token, cache=full_history.past_key_values)
            if not cache_equal(full_history.past_key_values, varied.past_key_values) or not shared_equal(
                full_history.shared_kv_states, varied.shared_kv_states
            ):
                raise RuntimeError("Routing changed a cache produced on the all-native history")
            if depth == 35 and not torch.equal(full_history.logits, varied.logits):
                raise RuntimeError("Restored full depth does not match the all-native history")
            with ExitStack() as stack:
                if depth == shallow:
                    stack.enter_context(group.fixed(blocks))
                if depth == 32:
                    stack.enter_context(probe.skip_layers((30, 31, 32)))
                    stack.enter_context(patch.object(probe.layers[33], "forward", blocks["33"].forward))
                base = probe.forward(token, cache=base.past_key_values)
            if not (
                torch.equal(base.logits, varied.logits)
                and cache_equal(base.past_key_values, varied.past_key_values)
                and shared_equal(base.shared_kv_states, varied.shared_kv_states)
            ):
                raise RuntimeError(f"Routed path mismatch at {prefix + j} depth {depth}")
        result.append(
            {
                "prefill": prefix,
                "depths": depths,
                "identical_logits_and_caches": True,
                "restored_logits_match_all_native_history": True,
            }
        )
    return result


@torch.no_grad()
def student_prefixes(probe, blocks, group, rows, pad, eos):
    records = []
    # Left padding and explicit masks preserve the per-example prompt positions.
    with group.fixed(blocks):
        for start in range(0, len(rows), 12):
            batch = rows[start : start + 12]
            prompts = [r["ids"][: r["prompt_length"]] for r in batch]
            width = max(map(len, prompts))
            ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=probe.device)
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=probe.device)
            result = probe.model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                use_cache=True,
                max_new_tokens=224,
                pad_token_id=pad,
            )
            for r, p, seq in zip(batch, prompts, result[:, width:].tolist(), strict=True):
                stop = next((i + 1 for i, t in enumerate(seq) if t in eos), len(seq))
                records.append(
                    {"id": r["id"], "ids": p + seq[:stop], "prompt_length": len(p), "context": "student"}
                )
    return records


@torch.no_grad()
def features(probe, group, blocks, rows, rng):
    first = min(set(group.wave) | set(group.layout.students))
    xs, ys = [], []
    for row in rows:
        ids = torch.tensor([row["ids"][:-1]], device=probe.device)
        where = range(row["prompt_length"] - 1, ids.shape[1])
        pos = torch.tensor(sorted(rng.sample(where, min(64, len(where)))), device=probe.device)
        prep = probe.prepare(ids)
        h = prep.hidden
        for i in range(probe.shared[0], first):
            h = probe.run_layer(prep, h, i)
        xs.append(h[0, pos].cpu())
        full = short = h
        for i in range(first, len(probe.layers)):
            full = probe.run_layer(prep, full, i)
            if i in group.wave:
                continue
            if i in group.layout.students:
                ple, kwargs = prep.layer_inputs[i]
                short = blocks[str(i)](short, ple, **kwargs)
            else:
                short = probe.run_layer(prep, short, i)
        full_top = probe.project(full[:, pos]).argmax(-1)
        short_top = probe.project(short[:, pos]).argmax(-1)
        ys.append((full_top != short_top).squeeze(0).float().cpu())
    return torch.cat(xs), torch.cat(ys)


def main(three_cycles=False):
    run = RUN.parent / "three-cycles/selector" if three_cycles else RUN
    run.mkdir(parents=True, exist_ok=True)
    weights = run.parent / "three15-tail-mixed/student.safetensors" if three_cycles else WEIGHTS
    layout = FRONT_LAYOUTS["three15-tail"] if three_cycles else LAYOUTS["late6"]
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    probe, tok = GemmaDepth.load(MODEL, "cuda:0", "sdpa")
    probe.model.requires_grad_(False)
    group = FixedPath(probe, layout)
    blocks = group.frozen_student(load_file(str(weights)))
    docs = [r for r in read_jsonl(PARENT / "corpus.jsonl") if r["source"] == "gsm8k-train"]
    rng.shuffle(docs)
    train, cal = docs[:1024], docs[1024:1184]
    write_json(
        run / "router-splits.json",
        {k: [r["id"] for r in rows] for k, rows in (("train", train), ("calibration", cal))},
    )
    checks = cached_check(probe, group, blocks, train[0]["ids"])
    print("cache parity passed", flush=True)
    eos = probe.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    extra = student_prefixes(probe, blocks, group, train[:144] + cal[:48], tok.pad_token_id, eos)
    write_jsonl(run / "student-prefixes.jsonl", extra)
    sets = []
    for j, rows in enumerate((train, cal)):
        contexts = [
            {**r, "ids": r["ids"][: r["prompt_length"]] + r["alt_reply"]} if "alt_reply" in r else r
            for r in rows
        ]
        contexts += extra[:144] if j == 0 else extra[144:]
        x, y = features(probe, group, blocks, contexts, rng)
        sets.append((x.to(probe.device), y.to(probe.device)))
        print("feature split", j, len(y), flush=True)
    (x, y), (cx, cy) = sets
    model = RiskRouter(x.shape[1]).to(probe.device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.02)
    for _ in range(6):
        for ix in torch.randperm(len(x), device=probe.device).split(512):
            loss = F.binary_cross_entropy_with_logits(model(x[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        scores = model(cx)
        thresholds = {str(q): torch.quantile(scores, 1 - q / 8).item() for q in ((4, 7) if three_cycles else (2, 4, 6))}
        threshold = thresholds["4"]
        save_file(
            {k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(run / "router.safetensors")
        )
        write_json(
            run / "router.json",
            {
                "thresholds": thresholds,
                **({"confidence": confidence_cutoff(scores, cy)} if three_cycles else {}),
                "checkpoint_sha256": digest(weights),
                "router_sha256": digest(run / "router.safetensors"),
                "parameters": sum(p.numel() for p in model.parameters()),
                "train_positions": len(y),
                "calibration_positions": len(cy),
                "calibration_disagreement_high": cy[scores >= threshold].mean().item(),
                "calibration_disagreement_low": cy[scores < threshold].mean().item(),
                "cache_checks": checks,
            },
        )
    print("router ready", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--three-cycles", action="store_true")
    main(parser.parse_args().three_cycles)
