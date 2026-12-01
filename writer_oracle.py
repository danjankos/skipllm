"""Online teacher interventions on the *student's* token stream, with separate caches."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import torch

from writer_alignment import splice_fa
from writer_bridge import compare_cache
from writer_followup import LAYOUTS, RUN, route, save
from writer_placement import aggregate, data, forced, load, metrics
from writer_trial import conditional


@contextmanager
def delta_kernels(layers, records, intervention=None):
    with ExitStack() as stack:
        for i, layer in enumerate(layers[16:], 16):
            if layer.layer_type != "linear_attention":
                continue
            m = layer.linear_attn
            for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                kernel = getattr(m, name)

                def run(q, k, v, *, idx=i, fn=kernel, **kwargs):
                    if intervention is None:
                        records[idx] = (q, k, v, kwargs["g"], kwargs["beta"])
                    else:
                        tq, k, v, kwargs["g"], kwargs["beta"] = records[idx]
                        if intervention == "exact":
                            q = tq
                    return fn(q, k, v, **kwargs)

                stack.enter_context(patch.object(m, name, run))
        yield


def reference(model, ids, cache=None):
    layers = model.model.language_model.layers
    records = {}
    with delta_kernels(layers, records):
        ref = conditional(model, ids, cache)
    kv = {
        i: (ref.past_key_values.layers[i].keys, ref.past_key_values.layers[i].values)
        for i, layer in enumerate(layers[16:], 16)
        if layer.layer_type == "full_attention"
    }
    return ref, records, kv


def intervene(model, ids, cache, records, kv, depth, mode):
    if mode not in {"gdn", "kv", "both", "exact", "own"}:
        raise ValueError(mode)
    layers = model.model.language_model.layers
    with (
        route(model, LAYOUTS["W2"], depth),
        delta_kernels(layers, records, mode)
        if mode in {"gdn", "both", "exact"}
        else nullcontext(),
        splice_fa(layers, kv, True)
        if mode in {"kv", "both", "exact"}
        else nullcontext(),
    ):
        return conditional(model, ids, cache)


def online_step(model, ids, student_cache, teacher_cache, depth, mode):
    ref, records, kv = reference(model, ids, teacher_cache)
    out = intervene(model, ids, student_cache, records, kv, depth, mode)
    return out, ref.past_key_values, ref.logits


@contextmanager
def native_prefix(model, depth):
    """Full native writers and readers up to a fixed exit, followed by the native norm/head."""

    def passthrough(hidden_states, **kwargs):
        return hidden_states

    with ExitStack() as stack:
        for layer in model.model.language_model.layers[depth:]:
            stack.enter_context(patch.object(layer, "forward", passthrough))
        yield


@torch.inference_mode()
def smoke():
    model, _ = load()
    seq = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    checks = []
    for mode in ("exact", "both", "gdn", "kv"):
        sc = tc = native = None
        divergent = False
        previous_greedy = None
        for j, ids in enumerate(
            [seq[:, :32], seq[:, 32:33], seq[:, 33:34], seq[:, 34:35]]
        ):
            # Feed an explicitly forced branch which differs from the teacher's greedy continuation.
            if previous_greedy is not None and torch.equal(ids, previous_greedy):
                ids = (ids + 1) % model.config.text_config.vocab_size
            if previous_greedy is not None:
                divergent |= bool((ids != previous_greedy).any())
            base = conditional(model, ids, native)
            native = base.past_key_values
            out, tc, ref = online_step(model, ids, sc, tc, 24, mode)
            sc = out.past_key_values
            previous_greedy = ref[:, -1].argmax(-1, keepdim=True)
            assert torch.equal(base.logits, ref)
            if mode == "exact":
                assert torch.equal(out.logits, ref), (
                    mode,
                    j,
                    (out.logits - ref).abs().max(),
                )
            if mode in ("gdn", "both", "exact"):
                for layer in (16, 17, 18, 20, 21, 22):
                    assert torch.equal(
                        sc.layers[layer].recurrent_states,
                        tc.layers[layer].recurrent_states,
                    )
            assert sc is not tc
            checks.append(
                {
                    "mode": mode,
                    "step": j,
                    "teacher_replay_exact": True,
                    "student_logits_exact": torch.equal(out.logits, ref),
                }
            )
        assert divergent
    prefix_checks = []
    for depth in (20, 22):
        sc = tc = nc = None
        for ids in [seq[:, :32], seq[:, 32:33], seq[:, 33:34]]:
            with native_prefix(model, depth):
                base = conditional(model, ids, nc)
                nc = base.past_key_values
            converted, tc, _ = online_step(model, ids, sc, tc, depth, "exact")
            sc = converted.past_key_values
            assert torch.equal(base.logits, converted.logits)
            prefix_checks.append(
                {"depth": depth, "input_length": ids.size(1), "exact": True}
            )
    restored = {}
    for name, src in LAYOUTS.items():
        if not src:
            continue
        full_cache = mixed_cache = None
        schedule = [(max(src), False), (24, False), (23, True), (24, False)]
        for j, (d, tail) in enumerate(schedule):
            ids = seq[:, :32] if j == 0 else seq[:, 31 + j : 32 + j]
            with route(model, src, 24):
                full = conditional(model, ids, full_cache)
            with route(model, src, d, keep_tail=tail):
                mixed = conditional(model, ids, mixed_cache)
            full_cache, mixed_cache = full.past_key_values, mixed.past_key_values
            assert compare_cache(full_cache, mixed_cache)
            if d == 24:
                assert torch.equal(full.logits, mixed.logits)
        restored[name] = {
            "schedule": schedule,
            "all_cache_fields_bitwise_equal": True,
            "restored_full_logits_bitwise_equal": True,
        }
    save(
        RUN / "oracle-ready.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "checks": checks,
            "restoration": restored,
            "native_prefix_identity": prefix_checks,
            "forced_off_teacher_greedy": True,
        },
    )


@torch.inference_mode()
def text_grid():
    model, _ = load()
    ds = data()
    layouts = {a: lambda src=s: route(model, src, 24) for a, s in LAYOUTS.items()}
    val = forced(model, ds["calibration"], layouts)
    test = forced(model, ds["test"][32:], layouts)
    save(
        RUN / "placement-text.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "val": val,
            "test": test,
            "summary": {a: aggregate(v) for a, v in test.items()},
        },
    )
    arms = [
        (m, d) for d in (20, 22, 24) for m in ("own", "kv", "gdn", "both", "exact")
    ] + [("own", 21), ("own", 23)]
    result = {f"{m}-{d}": [] for m, d in arms}
    for row in ds["test"][32:]:
        seq = torch.tensor([row["ids"]], device=model.device)
        ids = seq[:, :-1]
        ref, rec, kv = reference(model, ids)
        for mode, depth in arms:
            out = intervene(model, ids, None, rec, kv, depth, mode)
            if mode == "exact" and depth == 24:
                assert torch.equal(ref.logits, out.logits)
            result[f"{mode}-{depth}"].append(
                {"id": row["id"], **metrics(out.logits, ref.logits, seq[:, 1:])}
            )
    save(
        RUN / "memory-text.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "rows": result,
            "summary": {a: aggregate(v) for a, v in result.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "text"])
    args = p.parse_args()
    smoke() if args.action == "smoke" else text_grid()
