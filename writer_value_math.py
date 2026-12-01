"""Generate with W8's last V sourced from selected parts of the student's path."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

import writer_bridge as bridge
from writer_followup import generate, route
from writer_kv23 import W8
from writer_placement import data
from writer_trial import conditional

ARMS = ("v-own23", "v-plus-ffn22", "v-omit-ffn22")


@contextmanager
def value_intervention(model, mode):
    if mode not in (*ARMS, "identity"):
        raise ValueError(mode)
    layers = model.model.language_model.layers
    current = {}
    original_read, original_write = bridge.read, bridge.write

    def write(layer, source, embeddings, cache):
        bank = original_write(layer, source, embeddings, cache)
        if layer is layers[23]:
            current["source20"] = source
            current["cache"] = cache
        return bank

    def intermediate(module, args):
        current["post_gdn22"] = args[0]

    def read(layer, hidden, bank, embeddings, mask):
        if layer is layers[23]:
            source = current["source20"]
            if mode == "v-own23":
                source = hidden
            elif mode == "v-omit-ffn22":
                source = current["post_gdn22"]
            elif mode == "v-plus-ffn22":
                delta = hidden.float() - current["post_gdn22"].float()
                source = (source.float() + delta).to(hidden.dtype)
            m = layer.self_attn
            new = (
                m.v_proj(layer.input_layernorm(source))
                .view(*source.shape[:2], -1, m.head_dim)
                .transpose(1, 2)
            )
            cache = current["cache"]
            if cache is not None:
                assert cache.layers[23].values.data_ptr() == bank[1].data_ptr()
            # Replace just this step; previous steps already contain their own intervened Vs.
            bank[1][..., -new.shape[-2] :, :].copy_(new)
        return original_read(layer, hidden, bank, embeddings, mask)

    with (
        patch.object(bridge, "write", write),
        patch.object(bridge, "read", read),
        layers[22].post_attention_layernorm.register_forward_pre_hook(intermediate),
    ):
        yield


@torch.inference_mode()
def audit(model):
    ids = torch.tensor([data()["test"][0]["ids"]], device=model.device)

    def trace(mode):
        cache = None
        snapshots = []
        from contextlib import nullcontext

        with (
            route(model, W8, 24),
            value_intervention(model, mode) if mode else nullcontext(),
        ):
            for part in (ids[:, :24], ids[:, 24:25], ids[:, 25:26]):
                out = conditional(model, part, cache)
                cache = out.past_key_values
                snapshots.append(
                    (
                        out.logits[:, -1].clone(),
                        {k: v.clone() for k, v in bridge.cache_fields(cache)},
                    )
                )
        return snapshots

    baseline = trace(None)
    for mode in ("identity", *ARMS):
        past = None
        for (z, bank), (ref, expected) in zip(trace(mode), baseline, strict=True):
            for key in expected:
                if mode == "identity" or key != (23, "values"):
                    assert torch.equal(bank[key], expected[key])
            value = bank[(23, "values")]
            if past is not None:
                assert torch.equal(past, value[..., : past.shape[-2], :])
            past = value
            assert torch.equal(z, ref) == (mode == "identity")


def generate_path(model, tok, row, arm):
    with value_intervention(model, arm):
        return generate(model, tok, row, "W8")
