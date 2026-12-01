"""Distill existing W8 Writer rows with numeric-outcome or matched control teacher assignments."""

import argparse
import math
import os
from collections import Counter
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from writer_alignment import WriterWeights
from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_placement import aggregate, data, load, metrics
from writer_result import paired
from writer_task_policy import DESIGN, LEARNED, ROOT, sha


def train(arm):
    cfg = read(DESIGN)
    path = ROOT / "train.json"
    assert sha(path) == cfg["train_sha256"]
    rows = read(path)
    model, _ = load()
    weights = WriterWeights(model.model.language_model.layers, cfg["banks"])
    opt = torch.optim.AdamW(
        weights.parameters(), lr=cfg["peak_lr"], weight_decay=0, fused=True
    )
    scope = {k: v.numel() for k, v in weights.weights.items()}
    assert sum(scope.values()) == 19005440 and not any(
        v.requires_grad for v in model.parameters()
    )
    counts = Counter()
    diagnostics = []
    selected_steps = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for n, row in enumerate(rows):
        seq = torch.tensor([row["ids"]], device=model.device)
        ix = torch.tensor(row["positions"], device=model.device)
        target = seq[:, ix + 1]
        args = {"input_ids": seq[:, :-1], "logits_to_keep": ix, "use_cache": False}
        preserve = (
            row["kind"] == "preserve-w8"
            if arm == "conditional"
            else row.get("shuffled_w8", False)
            if arm == "shuffled"
            else False
        )
        if preserve:
            selected_steps.append(n)
        counts["w8_steps" if preserve else "native_steps"] += 1
        counts["input_tokens"] += seq.numel() - 1
        counts["kl_positions"] += ix.numel()
        with torch.no_grad():
            with route(model, W8 if preserve else (), 24):
                teach = model(**args).logits
            if n == 0:
                with route(model, W8, 24):
                    initial = model(**args).logits
            ref = F.log_softmax(teach.float(), dim=-1)
        opt.param_groups[0]["lr"] = (
            cfg["peak_lr"]
            * min(1, (n + 1) / 32)
            * (0.2 + 0.8 * (1 + math.cos(math.pi * n / (len(rows) - 1))) / 2)
        )
        opt.zero_grad(set_to_none=True)
        with weights.apply(), route(model, W8, 24):
            z = model(**args).logits
        assert z.shape == teach.shape and z.shape[:2] == target.shape
        if n == 0:
            assert torch.equal(z, initial)
            del initial
        pred = F.log_softmax(z.float(), dim=-1)
        kl = (ref.exp() * (ref - pred)).sum(-1).mean()
        ce = (
            -pred.gather(-1, target.unsqueeze(-1)).mean()
            if row["kind"] != "c4"
            else None
        )
        loss = kl if ce is None else kl + cfg["ce_math_weight"] * ce
        if ce is not None:
            counts["math_ce_positions"] += ix.numel()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            weights.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if n < 2 or (n + 1) % 64 == 0:
            info = {
                "step": n + 1,
                "kind": row["kind"],
                "w8_teacher": preserve,
                "kl": kl.item(),
                "ce": None if ce is None else ce.item(),
                "grad": grad.item(),
            }
            diagnostics.append(info)
            print(arm, info, flush=True)
        del teach, ref, z, pred, kl, ce, loss
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    assert (
        len(rows) == cfg["steps"]
        and counts["kl_positions"] == 36864
        and counts["math_ce_positions"] == 18432
    )
    assert counts["w8_steps"] == (0 if arm == "uniform" else 322)
    checkpoint = ROOT / (arm + ".safetensors")
    file = checkpoint.with_suffix(f".{os.getpid()}.tmp")
    save_file(
        {
            k: v.detach().bfloat16().cpu().contiguous()
            for k, v in weights.state_dict().items()
        },
        str(file),
    )
    file.replace(checkpoint)
    with torch.inference_mode():
        piece = seq[:, :32]
        with weights.apply(), route(model, W8, 24):
            expect = model(input_ids=piece, use_cache=False).logits
        weights.install()
        with route(model, W8, 24):
            installed = model(input_ids=piece, use_cache=False).logits
        assert torch.equal(expect, installed)
    save(
        ROOT / (arm + "-train.json"),
        {
            "arm": arm,
            "checkpoint_sha256": sha(checkpoint),
            "train_sha256": sha(path),
            "design_sha256": sha(DESIGN),
            "scope": scope,
            "steps": len(rows),
            "counts": dict(counts),
            "selected_w8_steps": selected_steps,
            "gpu": torch.cuda.get_device_name(),
            "gpu_seconds": seconds,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "initial_logits_exact": True,
            "installed_final_logits_exact": True,
            "history": diagnostics,
        },
    )


@torch.inference_mode()
def text_eval(arm, folder=ROOT):
    from writer_placement import step_cost
    from writer_ridge_audit import check_restoration
    from writer_task_policy import install

    model, _ = load()
    baseline = WriterWeights(model.model.language_model.layers, (21, 22, 23))
    saved = {
        k: m.weight[first:].clone() for k, (m, first) in baseline.projections.items()
    }
    checksum = install(model, arm, folder)
    folded = {
        k: m.weight[first:].clone() for k, (m, first) in baseline.projections.items()
    }

    def overwrite(rows):
        for k, (m, first) in baseline.projections.items():
            m.weight[first:].copy_(rows[k])

    rows = []
    for row in data()["test"][32:]:
        seq = torch.tensor([row["ids"]], device=model.device)
        overwrite(saved)
        teach = model(input_ids=seq[:, :-1], use_cache=False).logits
        overwrite(folded)
        with route(model, W8, 24):
            z = model(input_ids=seq[:, :-1], use_cache=False).logits
        rows.append({"id": row["id"], **metrics(z, teach, seq[:, 1:])})
    pieces = (seq[:, :40], seq[:, 40:41], seq[:, 41:42], seq[:, 42:43], seq[:, 43:44])
    depths = [20, 24, 21, 22, 24]
    fields = check_restoration(model, pieces, depths)
    with route(model, W8, 24):
        adapted_cost = step_cost(model, seq)
        overwrite(saved)
        base_cost = step_cost(model, seq)
    assert adapted_cost == base_cost
    base = read(RUN / "text-kv.json")["rows"]["W8"]
    save(
        folder / (arm + "-text.json"),
        {
            "rows": rows,
            "summary": aggregate(rows),
            "paired_vs_w8": paired(rows, base),
            "audit": {
                "depths": depths,
                "cache_fields": fields,
                "restored_own_logits_exact": True,
                "cost_equal_to_w8": True,
                **adapted_cost,
            },
            "checkpoint_sha256": checksum,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=LEARNED)
    p.add_argument("--text", action="store_true")
    a = p.parse_args()
    if a.text:
        text_eval(a.arm)
    else:
        train(a.arm)
