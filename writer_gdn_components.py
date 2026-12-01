"""Give a recurrent bank separate shallow sources for Q and for its state update."""

import argparse
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

from writer_bridge import cache_fields, compare_cache, relocated
from writer_followup import read, save
from writer_gdn_placement import DESIGN, SPLIT
from writer_kv23 import RUN, W8
from writer_trial import conditional


@contextmanager
def component_route(
    layers, bank, q_source, state_source, *, fused_reference=False, depth=24
):
    if bank not in (21, 22) or q_source not in (18, 20) or state_source not in (18, 20):
        raise ValueError("Expected GDN21/22 and source 18/20")
    layer = layers[bank]
    mixer = layer.linear_attn
    projection = mixer.in_proj_qkv
    project = projection.forward
    assert projection.bias is None
    early = None

    def cache_early(_module, args):
        nonlocal early
        early = layer.input_layernorm(args[0])

    def mixed(latest):
        q_input = early if q_source == 18 else latest
        state_input = early if state_source == 18 else latest
        width = mixer.key_dim
        if fused_reference:
            if q_source == state_source:
                return project(q_input)
            q = project(q_input)[..., :width]
            kv = project(state_input)[..., width:]
        else:
            q = F.linear(q_input, projection.weight[:width])
            kv = F.linear(state_input, projection.weight[width:])
        return torch.cat((q, kv), dim=-1)

    def from_early(module):
        forward = module.forward
        return lambda _x: forward(early)

    with ExitStack() as stack:
        stack.enter_context(relocated(layers, 16, [depth], sources=W8))
        if 18 in (q_source, state_source):
            stack.enter_context(layers[18].register_forward_pre_hook(cache_early))
        stack.enter_context(patch.object(projection, "forward", mixed))
        if state_source == 18:
            for module in (mixer.in_proj_a, mixer.in_proj_b):
                stack.enter_context(patch.object(module, "forward", from_early(module)))
        yield


@torch.inference_mode()
def audit(site):
    from writer_gdn_placement import mapping
    from writer_latency import MatrixCounts
    from writer_placement import load

    model, _ = load()
    layers = model.model.language_model.layers
    ids = torch.tensor([read(DESIGN)[SPLIT][0]["ids"][:42]], device=model.device)

    def evaluate(ctx):
        cache = None
        values = []
        with ctx:
            for seq in (ids[:, :40], ids[:, 40:41], ids[:, 41:42]):
                counter = MatrixCounts()
                with counter:
                    out = conditional(model, seq, cache)
                cache = out.past_key_values
                fields = {k: t.detach().clone() for k, t in cache_fields(cache)}
                values.append(
                    (
                        out.logits.detach().clone(),
                        fields,
                        counter.flops,
                        counter.operand_bytes,
                    )
                )
        return values

    observations = {}
    restore = {}
    for bank in (21, 22):
        refs = {
            s: evaluate(
                relocated(
                    layers,
                    16,
                    [24],
                    source_by_bank=mapping("W8" if s == 20 else f"gdn{bank}-18"),
                )
            )
            for s in (18, 20)
        }
        width = layers[bank].linear_attn.key_dim
        split_refs = {
            s: evaluate(component_route(layers, bank, s, s)) for s in (18, 20)
        }
        for q, state in ((20, 20), (18, 18), (18, 20), (20, 18)):
            reference = evaluate(
                component_route(layers, bank, q, state, fused_reference=True)
            )
            efficient = evaluate(component_route(layers, bank, q, state))
            checks = []
            for ref, fast, state_arm, q_arm, split_state, split_q in zip(
                reference,
                efficient,
                refs[state],
                refs[q],
                split_refs[state],
                split_refs[q],
                strict=True,
            ):
                logits, fields, flops, _ = ref
                assert (
                    fields.keys()
                    == state_arm[1].keys()
                    == q_arm[1].keys()
                    == fast[1].keys()
                )
                for k, t in fields.items():
                    if k == (bank, "conv_states"):
                        assert torch.equal(
                            t[:, :width], q_arm[1][k][:, :width]
                        ) and torch.equal(t[:, width:], state_arm[1][k][:, width:])
                        assert torch.equal(
                            fast[1][k][:, :width], split_q[1][k][:, :width]
                        ) and torch.equal(
                            fast[1][k][:, width:], split_state[1][k][:, width:]
                        )
                    else:
                        assert torch.equal(t, state_arm[1][k]), (bank, q, state, k)
                        assert torch.equal(fast[1][k], split_state[1][k])
                if q == state:
                    assert torch.equal(logits, state_arm[0]) and flops == state_arm[2]
                assert fast[2] == state_arm[2]
                checks.append(
                    {
                        "tokens": logits.shape[1],
                        "reference_matches_expected_cache_parts": True,
                        "split_kernel_matches_expected_cache_parts": True,
                        "split_projection_cache_exact_vs_fused": all(
                            torch.equal(t, fast[1][k]) for k, t in fields.items()
                        ),
                        "split_projection_logits_exact_vs_fused": torch.equal(
                            logits, fast[0]
                        ),
                        "split_projection_max_abs_logit_difference": (logits - fast[0])
                        .abs()
                        .max()
                        .item(),
                        "split_projection_top1_agreement": (
                            logits.argmax(-1) == fast[0].argmax(-1)
                        )
                        .float()
                        .mean()
                        .item(),
                        "split_matrix_flops": fast[2],
                        "fused_reference_matrix_flops": flops,
                    }
                )
            observations[f"{bank}_q{q}_state{state}"] = checks
            reference_cache = mixed_cache = None
            depths = (24, 20, 22, 21, 24)
            for step, depth in enumerate(depths):
                part = ids[:, :32] if step == 0 else ids[:, 31 + step : 32 + step]
                with component_route(layers, bank, q, state):
                    full = conditional(model, part, reference_cache)
                with component_route(layers, bank, q, state, depth=depth):
                    current = conditional(model, part, mixed_cache)
                reference_cache, mixed_cache = (
                    full.past_key_values,
                    current.past_key_values,
                )
                assert compare_cache(reference_cache, mixed_cache)
                if depth == 24:
                    assert torch.equal(full.logits, current.logits)
            restore[f"{bank}_q{q}_state{state}"] = {
                "depths": depths,
                "all_caches_bitwise_equal": True,
                "full_logits_bitwise_equal": True,
            }
    save(
        RUN / f"gdn-component-check-{site}.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "observations": observations,
            "restoration": restore,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("site")
    audit(p.parse_args().site)
