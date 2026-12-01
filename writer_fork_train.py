"""Continue a single warm Writer checkpoint with one fixed supervised position per fork question."""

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
from writer_fork_study import DESIGN, LEARNED, OLD, PLAN, ROOT, W8
from writer_placement import load
from writer_task_policy import install, sha
from writer_task_train import text_eval


def train(arm):
    cfg, plan = read(DESIGN), read(PLAN)
    train_file = OLD / "train.json"
    assert (
        sha(DESIGN) == plan["design_sha256"]
        and sha(train_file) == cfg["archive_train_sha256"]
    )
    rows = read(train_file)
    order = [i for epoch in plan["epochs"] for i in epoch]

    def sample(i):
        row = rows[i]
        choice = plan["choices"].get(str(i))
        pos = choice["positions"][arm] if choice else None
        if choice:
            assert choice["id"] == row["id"]
        return row["ids"], row["positions"][0], pos, bool(choice)

    train_sequence(
        arm,
        ROOT,
        DESIGN,
        PLAN,
        cfg["warm_sha256"],
        order,
        sample,
        cfg["peak_lr"],
        1.0,
        cfg["kl_positions"],
        480,
        160,
    )


def train_sequence(
    arm,
    root,
    design,
    plan_file,
    warm_digest,
    order,
    sample,
    peak_lr,
    ce_weight,
    n_anchors,
    n_steps,
    n_targets,
    *,
    warm_arm="uniform",
    warm_folder=OLD,
    answer_positions=None,
    answer_weight=1.0,
):
    root.mkdir(parents=True, exist_ok=True)
    model, _ = load()
    assert install(model, warm_arm, warm_folder) == warm_digest
    weights = WriterWeights(model.model.language_model.layers, (21, 22, 23))
    scope = {k: v.numel() for k, v in weights.weights.items()}
    assert sum(scope.values()) == 19005440 and not any(
        p.requires_grad for p in model.parameters()
    )
    opt = torch.optim.AdamW(
        weights.parameters(), lr=peak_lr, weight_decay=0, fused=True
    )
    counts, history = Counter(), []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step, i in enumerate(order):
        ids, first, pos, supervised = sample(i)
        seq = torch.tensor([ids], device=model.device)
        last = seq.shape[1] - 2
        n = min(n_anchors, last - first + 1)
        indices = (
            [first]
            if n == 1
            else [first + j * (last - first) // (n - 1) for j in range(n)]
        )
        assert n >= 1 and len(set(indices)) == n
        if pos is not None:
            indices.append(pos)
        common = [] if answer_positions is None else answer_positions(i)
        indices.extend(common)
        args = {
            "input_ids": seq[:, :-1],
            "logits_to_keep": torch.tensor(indices, device=model.device),
            "use_cache": False,
        }
        with torch.no_grad(), route(model, W8, 24):
            teacher = model(**args).logits
            target = teacher[:, :n].float().log_softmax(-1)
        opt.param_groups[0]["lr"] = (
            peak_lr
            * min(1, (step + 1) / 32)
            * (0.2 + 0.4 * (1 + math.cos(math.pi * step / (len(order) - 1))))
        )
        opt.zero_grad(set_to_none=True)
        with weights.apply(), route(model, W8, 24):
            logits = model(**args).logits
        if step == 0:
            assert torch.equal(teacher, logits)
        assert teacher.shape == logits.shape and logits.shape[1] == len(indices)
        pred = logits[:, :n].float().log_softmax(-1)
        kl = (target.exp() * (target - pred)).sum(-1).mean()
        ce = (
            F.cross_entropy(logits[:, n].float(), seq[:, pos + 1])
            if supervised
            else None
        )
        loss = kl if ce is None else kl + ce_weight * ce
        if common:
            common_logits = logits[0, -len(common) :].float()
            common_labels = seq[0, torch.as_tensor(common, device=model.device) + 1]
            loss = loss + answer_weight * F.cross_entropy(common_logits, common_labels)
            counts["answer_ce_positions"] += len(common)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            weights.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        counts.update(
            {
                "kl_positions": n,
                "math_ce_positions": int(supervised),
                "input_tokens": last + 1,
            }
        )
        if step < 2 or (step + 1) % 40 == 0:
            info = {
                "step": step + 1,
                "kl": kl.item(),
                "ce": None if ce is None else ce.item(),
                "grad": grad.item(),
            }
            history.append(info)
            print(arm, info, flush=True)
        del teacher, target, logits, pred, kl, ce, loss
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert len(order) == n_steps and counts["math_ce_positions"] == n_targets
    if root == ROOT:
        assert counts["kl_positions"] == 15360
    checkpoint = root / (arm + ".safetensors")
    tmp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
    save_file(
        {
            k: v.detach().bfloat16().cpu().contiguous()
            for k, v in weights.state_dict().items()
        },
        str(tmp),
    )
    tmp.replace(checkpoint)
    with torch.inference_mode():
        piece = seq[:, :32]
        with weights.apply(), route(model, W8, 24):
            expected = model(input_ids=piece, use_cache=False).logits
        weights.install()
        with route(model, W8, 24):
            assert torch.equal(expected, model(input_ids=piece, use_cache=False).logits)
    save(
        root / (arm + "-train.json"),
        {
            "arm": arm,
            "checkpoint_sha256": sha(checkpoint),
            "warm_sha256": warm_digest,
            "design_sha256": sha(design),
            "plan_sha256": sha(plan_file),
            "scope": scope,
            "steps": len(order),
            "counts": dict(counts),
            "gpu": torch.cuda.get_device_name(),
            "gpu_seconds": elapsed,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "initial_logits_exact": True,
            "installed_final_logits_exact": True,
            "history": history,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=LEARNED)
    p.add_argument("--text", action="store_true")
    a = p.parse_args()
    if a.text:
        text_eval(a.arm, ROOT)
    else:
        train(a.arm)
