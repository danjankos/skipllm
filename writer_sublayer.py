"""Move the final group of W8 Writers across FFN19 at fixed state capacity."""

import random
from contextlib import ExitStack
from statistics import median
from time import perf_counter

import torch

import writer_bridge
from writer_followup import LAYOUTS, greedy_decode, route, save
from writer_kv23 import RUN, W8
from writer_placement import aggregate, data, forced, load
from writer_result import paired
from writer_trial import conditional

ARMS = ("mid19-full", "mid19-skip")


def context(model, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return writer_bridge.relocated(
        model.model.language_model.layers,
        16,
        [24],
        sources=W8,
        sublayer_source=19,
        skip_source_ffn=arm == "mid19-skip",
    )


@torch.inference_mode()
def check(model):
    layers = model.model.language_model.layers
    ids = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    baseline = mixed = None
    pieces = (ids[:, :40], ids[:, 40:41], ids[:, 41:42], ids[:, 42:43])
    for i, part in enumerate(pieces):
        with context(model, "mid19-full"):
            ref = conditional(model, part, baseline)
        baseline = ref.past_key_values
        observed = []

        def log(tag, observed=observed):
            def hook(module, args):
                observed.append(tag)

            return hook

        skip = i in (0, 2)
        with (
            ExitStack() as hooks,
            context(model, "mid19-skip" if skip else "mid19-full"),
        ):
            for j in range(20, 24):
                writer = (
                    layers[j].self_attn.k_proj
                    if j == 23
                    else layers[j].linear_attn.in_proj_qkv
                )
                hooks.enter_context(writer.register_forward_pre_hook(log(j)))
            hooks.enter_context(layers[19].mlp.register_forward_pre_hook(log("ffn19")))
            out = conditional(model, part, mixed)
        mixed = out.past_key_values
        assert observed == [20, 21, 22, 23] + ([] if skip else ["ffn19"])
        assert writer_bridge.compare_cache(baseline, mixed) and torch.equal(
            ref.logits, out.logits
        ) == (not skip)
    # Independent control: compute the mid residual under ordinary W8 and supply it
    # to the same projections later at entrance 20. Compare full and cached behavior.
    from unittest.mock import patch

    reference = early = None
    original = writer_bridge.write
    bank_ids = {id(layer) for layer in layers[20:]}

    def retain(module, args):
        captured["residual"] = args[0]

    def delayed(layer, source, emb, cache):
        if id(layer) in bank_ids:
            source = captured["residual"]
        return original(layer, source, emb, cache)

    captured = {}
    for part in pieces[:2]:
        with (
            layers[19].post_attention_layernorm.register_forward_pre_hook(retain),
            patch.object(writer_bridge, "write", delayed),
            route(model, W8, 24),
        ):
            ref = conditional(model, part, reference)
        with context(model, "mid19-full"):
            out = conditional(model, part, early)
        reference, early = ref.past_key_values, out.past_key_values
        assert torch.equal(ref.logits, out.logits) and writer_bridge.compare_cache(
            reference, early
        )
    return {
        "cache_exact": True,
        "restored_full_logits_exact": True,
        "writes_before_ffn_once": True,
        "independent_delayed_reference_exact": True,
        "cached_lengths": [p.shape[1] for p in pieces],
    }


def generate(model, tok, row, arm):
    with context(model, arm):
        return {
            **greedy_decode(
                model, tok, row, lambda ids, cache: conditional(model, ids, cache)
            ),
            "mode": "post-attention",
            "sources": [16, 17, 18, 19, 19.5],
            "ffn19": arm == "mid19-full",
        }


@torch.inference_mode()
def text_run(site):
    model, _ = load()
    checks = check(model)
    make = {
        "W8": lambda: route(model, W8, 24),
        "W11": lambda: route(model, LAYOUTS["W11"], 24),
    }
    make.update({arm: lambda a=arm: context(model, a) for arm in ARMS})
    rows = forced(model, data()["test"][32:], make)
    save(
        RUN / f"sublayer-text-{site}.json",
        {
            "checks": checks,
            "gpu": torch.cuda.get_device_name(),
            "summary": {a: aggregate(v) for a, v in rows.items()},
            "rows": rows,
            "pairs": {
                a + " vs " + b: paired(rows[a], rows[b])
                for a, b in (
                    ("mid19-full", "W11"),
                    ("mid19-full", "W8"),
                    ("mid19-skip", "mid19-full"),
                )
            },
        },
    )


@torch.inference_mode()
def time_layouts(model, layouts, rows):
    from writer_placement import step_cost

    rng = random.Random(271127)
    times, counts = [], {}
    for index, row in enumerate(rows):
        ids = torch.tensor([row["ids"]], device=model.device)
        trial = {}
        for arm in rng.sample(list(layouts), len(layouts)):
            with layouts[arm]():
                if index == 0:
                    counts[arm] = step_cost(model, ids)
                cache = conditional(model, ids[:, :40]).past_key_values
                torch.cuda.synchronize()
                start = perf_counter()
                for j in range(40, 72):
                    out = conditional(model, ids[:, j : j + 1], cache)
                    out.logits[:, -1].argmax(-1).item()
                    cache = out.past_key_values
                torch.cuda.synchronize()
                trial[arm] = 1000 * (perf_counter() - start) / 32
        if index:
            times.append(trial)
    return times, counts


@torch.inference_mode()
def profile_run(site, ffn_first=False):
    model, _ = load()
    layouts = {"W0": lambda: route(model, (), 24), "W8": lambda: route(model, W8, 24)}
    if ffn_first:
        from writer_ffn_source import ARMS as arms
        from writer_ffn_source import context as make_context

        family = "ffn19"
    else:
        arms, make_context, family = ARMS, context, "sublayer"
    full, reduced = arms
    layouts.update({arm: lambda a=arm: make_context(model, a) for arm in arms})
    times, counts = time_layouts(model, layouts, data()["test"][32:41])
    for field in ("cache_bytes_41", "suffix_writer_projection_calls", "matrix_flops"):
        assert counts["W8"][field] == counts[full][field]
    for field in ("cache_bytes_41", "suffix_writer_projection_calls"):
        assert counts["W8"][field] == counts[reduced][field]
    assert counts[reduced]["matrix_flops"] < counts[full]["matrix_flops"]
    save(
        RUN / f"{family}-profile-{site}.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "context": "batch 1, 40 prompt tokens, fixed 32 cached steps; one warm-up then 8 paired passages, randomized order, synchronized wall ms/token including argmax",
            "counts": counts,
            "trials": times,
            "median_ms": {
                arm: median(trial[arm] for trial in times) for arm in layouts
            },
            "median_paired_speedup_vs_native": {
                arm: median(trial["W0"] / trial[arm] for trial in times)
                for arm in layouts
            },
        },
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("site")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--ffn-first-profile", action="store_true")
    a = p.parse_args()
    if a.profile or a.ffn_first_profile:
        profile_run(a.site, a.ffn_first_profile)
    else:
        text_run(a.site)
