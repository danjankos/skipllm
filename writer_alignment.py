"""Teacher-query alignment of Qwen3.5 GDN writers at unconditionally executed depth 24."""

import argparse
import json
import math
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from experiment import write_json
from writer_bridge import relocated
from writer_placement import (
    LOSS_ARMS,
    RUN,
    aggregate,
    cached,
    context,
    data,
    load,
    metrics,
)

SOURCES = (16, 20)


class WriterWeights(torch.nn.Module):
    """FP32 masters for the trainable rows of the existing writer projections."""

    def __init__(self, layers, indices=range(16, 24), *, projection_names=None):
        super().__init__()
        self.weights = torch.nn.ParameterDict()
        self.projections = {}
        for i in indices:
            l = layers[i]
            if l.layer_type == "full_attention":
                specs = [
                    (name, getattr(l.self_attn, name), 0)
                    for name in ("k_proj", "v_proj")
                ]
            else:
                m = l.linear_attn
                specs = [
                    ("in_proj_qkv", m.in_proj_qkv, m.key_dim),
                    ("in_proj_a", m.in_proj_a, 0),
                    ("in_proj_b", m.in_proj_b, 0),
                ]
            for name, proj, start in specs:
                if projection_names is not None and name not in projection_names:
                    continue
                key = f"{i}_{name}"
                self.projections[key] = (proj, start)
                self.weights[key] = torch.nn.Parameter(
                    proj.weight[start:].detach().float().clone()
                )

    @contextmanager
    def apply(self):
        with ExitStack() as stack:
            for k, (proj, first) in self.projections.items():

                def project(x, proj=proj, first=first, k=k):
                    weight = self.weights[k].to(x.dtype)
                    if first:
                        weight = torch.cat([proj.weight[:first], weight])
                    return F.linear(x, weight, proj.bias)

                stack.enter_context(patch.object(proj, "forward", project))
            yield

    @torch.no_grad()
    def install(self):
        # Permanent installation only on a dedicated evaluation model. No added inference projections.
        for k, (proj, start) in self.projections.items():
            proj.weight[start:].copy_(self.weights[k])


@contextmanager
def record_rnn(layers, store, teacher=None, splice=None):
    """Probe both memories with teacher q after the native convolution/head expansion."""
    with ExitStack() as stack:
        for index in range(16, 24):
            if layers[index].layer_type == "full_attention":
                continue
            m = layers[index].linear_attn
            kernel = m.chunk_gated_delta_rule

            def run(q, k, v, *, idx=index, fn=kernel, **kwargs):
                if kwargs["initial_state"] is not None:
                    raise ValueError(
                        "The diagnostic expects complete, unpadded prefixes"
                    )
                if teacher is None:
                    out = fn(q, k, v, **kwargs)
                    store[idx] = {
                        "q": q,
                        "k": k,
                        "v": v,
                        "g": kwargs["g"],
                        "beta": kwargs["beta"],
                        "read": out[0],
                    }
                    return out
                t = teacher[idx]
                if splice:
                    query = t["q"] if "query" in splice else q
                    if "state" in splice:
                        k, v = t["k"], t["v"]
                        kwargs = {**kwargs, "g": t["g"], "beta": t["beta"]}
                    return fn(query, k, v, **kwargs)
                out = fn(q, k, v, **kwargs)
                # State updates use k,v,g,beta only; using another q changes only the read.
                store[idx] = fn(t["q"], k, v, **kwargs)[0]
                return out

            stack.enter_context(patch.object(m, "chunk_gated_delta_rule", run))
        yield


def norm_error(estimate, reference):
    ref = reference.float()
    return (estimate.float() - ref).square().mean() / ref.square().mean().clamp_min(
        1e-8
    )


def teacher(model, ids):
    l = model.model.language_model.layers
    rnn, kv, out = {}, {}, {}
    with (
        torch.no_grad(),
        record_rnn(l, rnn),
        relocated(l, 16, [24], native_sources=True, memories=kv, outputs=out),
    ):
        logits = model(input_ids=ids, use_cache=False).logits
    return logits, rnn, kv, out


def losses(model, weights, ids, ref):
    logits, rnn, kv, out = ref
    l = model.model.language_model.layers
    probe, student_kv, h = {}, {}, {}
    with (
        weights.apply(),
        record_rnn(l, probe, rnn),
        relocated(l, 16, [24], sources=SOURCES, memories=student_kv, outputs=h),
    ):
        z = model(input_ids=ids, use_cache=False).logits
    t = F.log_softmax(logits.float(), dim=-1)
    kl = (t.exp() * (t - F.log_softmax(z.float(), dim=-1))).sum(-1).mean()
    return z, {
        "kl": kl,
        "read": torch.stack(
            [norm_error(probe[i], r["read"]) for i, r in rnn.items()]
        ).mean(),
        "kv": torch.stack(
            [
                norm_error(s, t)
                for i in kv
                for s, t in zip(student_kv[i], kv[i], strict=True)
            ]
        ).mean(),
        "hidden": torch.stack([norm_error(h[i], out[i]) for i in out]).mean(),
    }


def train(arm, smoke=False):
    model, _ = load()
    l = model.model.language_model.layers
    weights = WriterWeights(l)
    rows = data()["train"]
    spec = json.loads((RUN / "study.json").read_text())["e8"]
    folder = RUN / arm
    folder.mkdir(exist_ok=True)
    opt = torch.optim.AdamW(
        weights.parameters(), lr=spec["peak_lr"], weight_decay=0, fused=True
    )
    history = []
    train = rows[:2] if smoke else rows
    for step, r in enumerate(train):
        lr = (
            spec["peak_lr"]
            * min(1, (step + 1) / 32)
            * (0.2 + 0.8 * (1 + math.cos(math.pi * step / (len(rows) - 1))) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        ids = torch.tensor([r["ids"][:-1]], device=model.device)
        ref = teacher(model, ids)
        opt.zero_grad(set_to_none=True)
        z, terms = losses(model, weights, ids, ref)
        if step == 0:
            with torch.no_grad():
                native = model(input_ids=ids, use_cache=False).logits
                with context(model, SOURCES):
                    initial = model(input_ids=ids, use_cache=False).logits
            if not torch.equal(ref[0], native) or not torch.equal(z.detach(), initial):
                raise RuntimeError("Teacher split or untrained student differs from its original layout")
            del native, initial
        loss = terms["kl"]
        for k, w in spec["weights"].items():
            enabled = (
                arm == "aligned"
                or (k == "read" and arm == "read")
                or (k in ("kv", "hidden") and arm == "kv-hidden")
            )
            loss = loss + terms[k] * (w if enabled else 0.0)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            weights.parameters(), 1.0, error_if_nonfinite=True
        )
        if step == 0 or (step + 1) % 64 == 0 or step + 1 == len(train):
            record = {
                "step": step + 1,
                **{k: float(v.detach()) for k, v in terms.items()},
                "grad_norm": float(grad),
            }
            history.append(record)
            print(arm, record, flush=True)
        opt.step()
        del z, terms, loss, ref
    if smoke:
        return
    tmp = folder / "writer.tmp"
    save_file(
        {
            k: v.detach().bfloat16().cpu().contiguous()
            for k, v in weights.state_dict().items()
        },
        str(tmp),
    )
    tmp.replace(folder / "writer.safetensors")
    write_json(
        folder / "training.json",
        {
            "steps": len(train),
            "tokens": spec["tokens"],
            "trainable_parameters": sum(p.numel() for p in weights.parameters()),
            "history": history,
            "training_gpu": torch.cuda.get_device_name(),
            "initial_logits_exact": True,
            "peak_lr": spec["peak_lr"],
        },
    )


def load_arm(model, arm):
    w = WriterWeights(model.model.language_model.layers)
    if arm != "unaligned":
        w.load_state_dict(load_file(str(RUN / arm / "writer.safetensors")))
    return w.eval().requires_grad_(False)


@contextmanager
def splice_fa(layers, kv, enabled):
    # Substitute exact teacher K,V at the read site, preserving the student's FA query.
    from writer_bridge import read as original

    def override(layer, h, memory, embeddings, mask):
        if enabled and layer.layer_type == "full_attention":
            memory = kv[layer.self_attn.layer_idx]
        return original(layer, h, memory, embeddings, mask)

    with patch("writer_bridge.read", override):
        yield


@torch.inference_mode()
def evaluate(arm):
    model, _ = load()
    l = model.model.language_model.layers
    w = load_arm(model, arm)
    out = []
    for pos, r in enumerate(data()["test"]):
        seq = torch.tensor([r["ids"]], device=model.device)
        ids = seq[:, :-1]
        ref = teacher(model, ids)
        z, terms = losses(model, w, ids, ref)
        rec = {
            "id": r["id"],
            **metrics(z, ref[0], seq[:, 1:]),
            "diagnostics": {k: float(v) for k, v in terms.items()},
        }
        # Pre-registered first 32 fresh passages. Cross exact teacher state and q sources.
        if 32 <= pos < 64:
            rec["splices"] = {}
            for mode in ("state", "query", "state+query"):
                with (
                    w.apply(),
                    record_rnn(l, {}, ref[1], splice=mode),
                    splice_fa(l, ref[2], "state" in mode),
                    relocated(l, 16, [24], sources=SOURCES),
                ):
                    s = model(input_ids=ids, use_cache=False).logits
                if mode == "state+query" and not torch.equal(s, ref[0]):
                    raise RuntimeError(
                        "Restoring all exact teacher memories and GDN reads failed identity"
                    )
                rec["splices"][mode] = metrics(s, ref[0], seq[:, 1:])
        out.append(rec)
    chosen = out[32:]
    diag = {
        k: sum(r["diagnostics"][k] * r["n"] for r in chosen)
        / sum(r["n"] for r in chosen)
        for k in chosen[0]["diagnostics"]
    }

    @contextmanager
    def aligned_path():
        with w.apply(), context(model, SOURCES):
            yield

    decode = cached(model, data()["test"][32:64], {arm: aligned_path})[arm]
    write_json(
        RUN / arm / "evaluation.json",
        {
            "legacy": aggregate(out[:32]),
            "fresh": aggregate(chosen),
            "fresh_diagnostics": diag,
            "cached": aggregate(decode),
            "cached_rows": decode,
            "splices": {
                key: aggregate([r["splices"][key] for r in chosen[:32]])
                for key in chosen[0]["splices"]
            },
            "unspliced_same32": aggregate(chosen[:32]),
            "rows": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "evaluate", "smoke"])
    p.add_argument("arm", choices=(*LOSS_ARMS, "unaligned"))
    args = p.parse_args()
    train(args.arm, args.action == "smoke") if args.action in (
        "train",
        "smoke",
    ) else evaluate(args.arm)
