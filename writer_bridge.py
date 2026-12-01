"""Read-only suffix for unpadded Qwen3.5 text sequences, with relocated native memory projections."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    eager_attention_forward,
)


def rotate(x, embeddings):
    # Qwen supports partial RoPE. Reuse the same native routine for both projections.
    return apply_rotary_pos_emb(x, x, *embeddings)[0]


def layer_type(layer):
    return getattr(layer, "layer_type", None) or layer.block_type


def write(layer, source, embeddings, cache):
    h = layer.input_layernorm(source)
    if layer_type(layer) == "full_attention":
        m = layer.self_attn
        shape = (*h.shape[:2], -1, m.head_dim)
        k = rotate(m.k_norm(m.k_proj(h).view(shape)).transpose(1, 2), embeddings)
        v = m.v_proj(h).view(shape).transpose(1, 2)
        return (k, v) if cache is None else cache.update(k, v, m.layer_idx)
    m = layer.linear_attn
    # The native delta implementation also performs the gated read. Expose its pre-gate
    # readout and compute the gate and output projection once in the optional reader.
    with (
        patch.object(
            m.in_proj_z, "forward", lambda x: x.new_empty((*x.shape[:2], 1)).expand(*x.shape[:2], m.value_dim)
        ),
        patch.object(m.norm, "forward", lambda core, z: core),
        patch.object(m.out_proj, "forward", lambda core: core),
    ):
        return m(h, cache_params=cache, attention_mask=None)


def read_mixer(layer, hidden, memory, embeddings, mask):
    h = layer.input_layernorm(hidden)
    if layer_type(layer) == "linear_attention":
        m = layer.linear_attn
        z = m.in_proj_z(h).reshape(-1, m.head_v_dim)
        gated = m.norm(memory.reshape(-1, m.head_v_dim), z).view(*h.shape[:2], -1)
        mixer = m.out_proj(gated)
    else:
        m = layer.self_attn
        q, gate = m.q_proj(h).view(*h.shape[:2], -1, 2 * m.head_dim).chunk(2, dim=-1)
        q = rotate(m.q_norm(q).transpose(1, 2), embeddings)
        kernel = ALL_ATTENTION_FUNCTIONS.get_interface(m.config._attn_implementation, eager_attention_forward)
        attn, _ = kernel(m, q, *memory, mask, dropout=0.0, scaling=m.scaling)
        mixer = m.o_proj(
            attn.reshape(*h.shape[:2], -1).contiguous() * gate.reshape(*h.shape[:2], -1).sigmoid()
        )
    return mixer


def read(layer, hidden, memory, embeddings, mask, *, after_mixer=None, skip_ffn=False):
    residual = hidden + read_mixer(layer, hidden, memory, embeddings, mask)
    if after_mixer is not None:
        after_mixer(residual)
    if skip_ffn:
        return residual
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


@contextmanager
def relocated(
    layers, boundary, depth, *, native_sources=False, sources=None, memories=None,
    outputs=None, source_by_bank=None, skip_readers=(), sublayer_source=None, skip_source_ffn=False, source_reader=None,
):
    """Write each suffix bank at its mandatory source, independently of optional reader execution."""
    if not 0 <= boundary <= depth[0] <= len(layers):
        raise ValueError("Invalid dependency boundary or depth")
    starts = tuple(sources or (boundary,))
    if starts != tuple(sorted(set(starts))) or starts[0] != boundary or starts[-1] > depth[0]:
        raise ValueError("Every writer source must be reached at every allowed depth")
    if source_by_bank is None:
        groups = {i: range(i, end) for i, end in zip(starts, (*starts[1:], len(layers)), strict=True)}
    else:
        if native_sources or sources or set(source_by_bank) != set(range(boundary, len(layers))):
            raise ValueError("Explicit placement requires one source for every suffix bank")
        groups = {}
        for bank_id, entry in sorted(source_by_bank.items()):
            if not boundary <= entry <= min(bank_id, depth[0]):
                raise ValueError("Writer source must precede its reader and be mandatory")
            groups.setdefault(entry, []).append(bank_id)
    skip_readers = frozenset(skip_readers)
    if skip_readers and (
        native_sources or any(i < max(groups) or i >= depth[0] for i in skip_readers)
    ):
        raise ValueError("Only readers free of later writer dependencies may be skipped")
    if skip_source_ffn and sublayer_source is None:
        raise ValueError("A partial reader requires a post-attention writer source")
    if sublayer_source is not None:
        # The source reader publishes its residual before executing its optional branch.
        if (native_sources or sublayer_source + 1 not in groups
                or not boundary <= sublayer_source < depth[0] or sublayer_source in skip_readers):
            raise ValueError("Post-attention source must execute and precede an existing entry group")
        mid_banks = groups.pop(sublayer_source + 1)
    bank = {}
    with ExitStack() as stack:
        for i in range(boundary, len(layers)):

            def dispatch(
                hidden_states,
                *,
                position_embeddings,
                attention_mask=None,
                past_key_values=None,
                i=i,
                **kwargs,
            ):
                if native_sources:
                    bank[i] = write(layers[i], hidden_states, position_embeddings, past_key_values)
                elif i in groups:
                    for j in groups[i]:
                        bank[j] = write(layers[j], hidden_states, position_embeddings, past_key_values)
                if i >= depth[0] or i in skip_readers:
                    return hidden_states
                if memories is not None and layer_type(layers[i]) == "full_attention":
                    memories[i] = bank[i]
                if i == sublayer_source:
                    def write_mid(residual):
                        for j in mid_banks:
                            bank[j] = write(layers[j], residual, position_embeddings, past_key_values)
                    reader = read if source_reader is None else source_reader
                    value = reader(layers[i], hidden_states, bank[i], position_embeddings, attention_mask,
                                 after_mixer=write_mid, skip_ffn=skip_source_ffn)
                else:
                    value = read(layers[i], hidden_states, bank[i], position_embeddings, attention_mask)
                if outputs is not None:
                    outputs[i] = value
                return value

            stack.enter_context(patch.object(layers[i], "forward", dispatch))
        yield


def cache_fields(cache):
    for n, layer in enumerate(cache.layers):
        for field in ("keys", "values", "conv_states", "recurrent_states"):
            x = getattr(layer, field, None)
            if isinstance(x, torch.Tensor):
                yield (n, field), x
            elif isinstance(x, dict):
                for index, state in x.items():
                    if isinstance(state, torch.Tensor):
                        name = field if index == 0 else f"{field}.{index}"
                        yield (n, name), state


def compare_cache(a, b):
    left, right = dict(cache_fields(a)), dict(cache_fields(b))
    return left.keys() == right.keys() and all(torch.equal(v, right[k]) for k, v in left.items())
