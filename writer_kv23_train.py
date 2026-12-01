"""Compare two frozen-Reader W8 adaptations with the same ordered KL targets."""

import argparse
import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from writer_alignment import WriterWeights
from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_placement import RUN as OLD
from writer_placement import aggregate, data, load, metrics
from writer_result import paired

COVERAGE_ARMS = ("early-targets", "spread-targets")
ARMS = ("target23", "multi", "k23", "v23", *COVERAGE_ARMS)


def weights_for(model, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return WriterWeights(
        model.model.language_model.layers,
        range(16, 24) if arm == "multi" else (23,),
        projection_names={"k23": ("k_proj",), "v23": ("v_proj",)}.get(arm),
    )


def install(model, arm):
    w = weights_for(model, arm)
    w.load_state_dict(load_file(str(RUN / arm / "writer.safetensors")))
    w.install()


@torch.no_grad()
def install_joint_component(model, arm):
    """Install one projection of target23 and verify both live layer-23 weights."""
    selected = {"joint-k": "k", "joint-v": "v"}[arm]
    checkpoint = RUN / "target23" / "writer.safetensors"
    state = load_file(str(checkpoint))
    assert set(state) == {"weights.23_k_proj", "weights.23_v_proj"}
    attn = model.model.language_model.layers[23].self_attn
    other = attn.v_proj if selected == "k" else attn.k_proj
    untouched = other.weight.detach().clone()
    adapter = weights_for(model, selected + "23")
    key = f"weights.23_{selected}_proj"
    adapter.load_state_dict({key: state[key]})
    weight = getattr(attn, selected + "_proj").weight
    expected = state[key].to(weight)
    assert not torch.equal(weight, expected)
    adapter.install()
    assert torch.equal(weight, expected) and torch.equal(other.weight, untouched)
    return hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def train(arm):
    model, _ = load()
    spec = read(OLD / "study.json")["e8"]
    train_rows = (
        read(RUN / "coverage-train.json") if arm in COVERAGE_ARMS else data()["train"]
    )
    data_hash = hashlib.sha256(
        json.dumps(train_rows, sort_keys=True).encode()
    ).hexdigest()
    if arm in COVERAGE_ARMS:
        assert data_hash == read(RUN / "coverage-design.json")["train_sha256"]
    folder = RUN / arm
    folder.mkdir(exist_ok=True)
    weights = weights_for(model, arm)
    assert not any(p.requires_grad for p in model.parameters())
    optimizer = torch.optim.AdamW(
        weights.parameters(), lr=spec["peak_lr"], weight_decay=0, fused=True
    )
    layers = model.model.language_model.layers

    def observe(container):
        def store(module, args):
            container.append(args[0].detach())

        return store

    scope = {k: p.numel() for k, p in weights.weights.items()}
    if arm == "target23" or arm in COVERAGE_ARMS:
        assert scope == {"23_k_proj": 1048576, "23_v_proj": 1048576}
    if arm in ("k23", "v23"):
        assert scope == {f"23_{arm[0]}_proj": 1048576}
    history, source_audit = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    positions = 0
    for step, row in enumerate(train_rows):
        ids = torch.tensor([row["ids"][:-1]], device=model.device)
        audit = step in (0, len(train_rows) - 1)
        with torch.no_grad():
            if audit:
                native_entry = []
                with layers[20].register_forward_pre_hook(observe(native_entry)):
                    teacher = model(input_ids=ids, use_cache=False).logits
            else:
                teacher = model(input_ids=ids, use_cache=False).logits
            if step == 0:
                with route(model, W8, 24):
                    base = model(input_ids=ids, use_cache=False).logits
        optimizer.param_groups[0]["lr"] = (
            spec["peak_lr"]
            * min(1, (step + 1) / 32)
            * (0.2 + 0.8 * (1 + math.cos(math.pi * step / (len(train_rows) - 1))) / 2)
        )
        optimizer.zero_grad(set_to_none=True)
        with weights.apply(), route(model, W8, 24):
            if audit:
                entry, key, value = [], [], []
                attn = layers[23].self_attn
                with (
                    layers[20].register_forward_pre_hook(observe(entry)),
                    attn.k_proj.register_forward_pre_hook(observe(key)),
                    attn.v_proj.register_forward_pre_hook(observe(value)),
                ):
                    logits = model(input_ids=ids, use_cache=False).logits
                expected = layers[23].input_layernorm(entry[0])
                assert (
                    len(entry) == len(key) == len(value) == 1
                    and torch.equal(expected, key[0])
                    and torch.equal(expected, value[0])
                )
                source_audit.append(
                    {
                        "step": step + 1,
                        "actual_w8_source_matches_k_and_v_inputs": True,
                        "same_entry_as_native_on_this_example": torch.equal(
                            entry[0], native_entry[0]
                        ),
                    }
                )
            else:
                logits = model(input_ids=ids, use_cache=False).logits
        if step == 0:
            assert torch.equal(base, logits)
            del base
        kept = ids.numel()
        if arm in COVERAGE_ARMS and "early_targets" in row:
            indices = torch.tensor(row[arm.replace("-", "_")], device=ids.device)
            teacher = teacher.index_select(1, indices)
            logits = logits.index_select(1, indices)
            kept = indices.numel()
        ref = F.log_softmax(teacher.float(), dim=-1)
        loss = (
            (ref.exp() * (ref - F.log_softmax(logits.float(), dim=-1))).sum(-1).mean()
        )
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            weights.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        positions += kept
        if step == 0 or (step + 1) % 64 == 0:
            rec = {"step": step + 1, "kl": loss.item(), "grad_norm": grad.item()}
            history.append(rec)
            print(arm, rec, flush=True)
        del teacher, ref, logits, loss
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert len(train_rows) == spec["steps"] and positions == spec["tokens"]
    state = {
        k: v.detach().bfloat16().cpu().contiguous()
        for k, v in weights.state_dict().items()
    }
    tmp = folder / "writer.tmp"
    save_file(state, str(tmp))
    tmp.replace(folder / "writer.safetensors")
    save(
        folder / "training.json",
        {
            "arm": arm,
            "sources": W8,
            "depth": 24,
            "steps": len(train_rows),
            "positions": positions,
            "data_sha256": data_hash,
            "parameters": sum(scope.values()),
            "scope": scope,
            "gpu": torch.cuda.get_device_name(),
            "gpu_seconds": seconds,
            "time_scope": "One exclusive GPU; synchronized wall time from first teacher step through last optimizer step including source audits; excludes loading, checkpoint IO and evaluation.",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "source_audit": source_audit,
            "history": history,
        },
    )
    with torch.inference_mode():
        sample = ids[:, :32]
        with weights.apply(), route(model, W8, 24):
            expected = model(input_ids=sample, use_cache=False).logits
        install(model, arm)
        with route(model, W8, 24):
            actual = model(input_ids=sample, use_cache=False).logits
        assert torch.equal(expected, actual)


@torch.inference_mode()
def evaluate(arm):
    model, _ = load()
    w = weights_for(model, arm)
    w.load_state_dict(load_file(str(RUN / arm / "writer.safetensors")))
    rows = []
    for row in data()["test"][32:]:
        seq = torch.tensor([row["ids"]], device=model.device)
        ids = seq[:, :-1]
        teacher = model(input_ids=ids, use_cache=False).logits
        with w.apply(), route(model, W8, 24):
            z = model(input_ids=ids, use_cache=False).logits
        rows.append({"id": row["id"], **metrics(z, teacher, seq[:, 1:])})
    base = read(RUN / "text-kv.json")["rows"]["W8"]
    save(
        RUN / arm / "text.json",
        {"rows": rows, "summary": aggregate(rows), "paired_vs_W8": paired(rows, base)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "evaluate"])
    p.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    train(a.arm) if a.action == "train" else evaluate(a.arm)
