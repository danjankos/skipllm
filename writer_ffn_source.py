"""Use one FFN19 evaluation as the last mandatory writer source, with optional FA19 reading."""

import torch

import writer_bridge as bridge
from writer_followup import greedy_decode, route, save
from writer_kv23 import RUN, W8
from writer_placement import aggregate, data, forced, load
from writer_result import paired
from writer_trial import conditional

ARMS = ("ffn19-full", "ffn19-skip")


def context(model, arm):
    if arm not in ARMS:
        raise ValueError(arm)

    def reader(layer, h, bank, emb, mask, *, after_mixer, skip_ffn):
        assert not skip_ffn
        ffn = layer.mlp(layer.post_attention_layernorm(h))
        writer_input = h + ffn
        after_mixer(writer_input)
        if arm == "ffn19-skip":
            return writer_input
        return (h + bridge.read_mixer(layer, h, bank, emb, mask)) + ffn

    return bridge.relocated(
        model.model.language_model.layers,
        16,
        [24],
        sources=W8,
        sublayer_source=19,
        source_reader=reader,
    )


@torch.inference_mode()
def check(model):
    from contextlib import ExitStack

    attn = model.model.language_model.layers[19]
    ids = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    reference = actual = None
    for index, part in enumerate(
        (ids[:, :40], ids[:, 40:41], ids[:, 41:42], ids[:, 42:43])
    ):
        with context(model, "ffn19-full"):
            ref = conditional(model, part, reference)
        reference = ref.past_key_values
        events = []

        def observe(name, events=events):
            def hook(module, args):
                events.append(name)

            return hook

        skip = index in (0, 2)
        with (
            ExitStack() as hooks,
            context(model, "ffn19-skip" if skip else "ffn19-full"),
        ):
            hooks.enter_context(
                attn.self_attn.k_proj.register_forward_pre_hook(observe("K19"))
            )
            hooks.enter_context(
                attn.self_attn.q_proj.register_forward_pre_hook(observe("Q19"))
            )
            hooks.enter_context(attn.mlp.register_forward_pre_hook(observe("FFN19")))
            hooks.enter_context(
                model.model.language_model.layers[
                    23
                ].self_attn.v_proj.register_forward_pre_hook(observe("V23"))
            )
            out = conditional(model, part, actual)
        actual = out.past_key_values
        assert events == ["K19", "FFN19", "V23"] + ([] if skip else ["Q19"])
        assert bridge.compare_cache(reference, actual) and torch.equal(
            ref.logits, out.logits
        ) == (not skip)
    return {
        "cache_and_restoration_exact": True,
        "ffn_once": True,
        "writer_precedes_optional_query": True,
    }


def generate(model, tok, row, arm, **generation):
    with context(model, arm):
        return {
            **greedy_decode(
                model,
                tok,
                row,
                lambda ids, cache: conditional(model, ids, cache),
                **generation,
            ),
            "mode": "ffn-source",
            "sources": [16, 17, 18, 19, "FFN19"],
            "attention19_reader": arm == "ffn19-full",
        }


@torch.inference_mode()
def measure(site):
    from writer_placement import step_cost

    model, _ = load()
    checks = check(model)
    layouts = {"W8": lambda: route(model, W8, 24)}
    layouts.update({a: lambda arm=a: context(model, arm) for a in ARMS})
    ids = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    counts = {}
    for a, make in layouts.items():
        with make():
            counts[a] = step_cost(model, ids)
    for field in ("matrix_flops", "suffix_writer_projection_calls", "cache_bytes_41"):
        assert counts["W8"][field] == counts["ffn19-full"][field]
    assert counts["ffn19-skip"]["matrix_flops"] < counts["W8"]["matrix_flops"]
    assert counts["ffn19-skip"]["cache_bytes_41"] == counts["W8"]["cache_bytes_41"]
    rows = forced(model, data()["test"][32:], layouts)
    save(
        RUN / f"ffn19-text-{site}.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "checks": checks,
            "counts": counts,
            "summary": {a: aggregate(v) for a, v in rows.items()},
            "rows": rows,
            "pairs": {
                a + " vs " + b: paired(rows[a], rows[b])
                for a, b in (("ffn19-full", "W8"), ("ffn19-skip", "ffn19-full"))
            },
        },
    )


if __name__ == "__main__":
    import sys

    measure(sys.argv[1])
