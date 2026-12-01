"""Causal decoder with optional shared cross-decoder memory and contiguous Reader skips."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    width: int = 768
    heads: int = 12
    kv_heads: int = 3
    vocab: int = 4096
    max_seq: int = 4096
    layers: int = 36
    split: int = 18
    keep_tail: int = 3

    @property
    def dim(self):
        return self.width // self.heads

    def middle(self, k, start=None):
        span = self.layers - self.split - self.keep_tail
        if not 0 <= k <= span:
            raise ValueError("skip exceeds optional Reader range")
        offset = (span - k) // 2 if start is None else start
        if not 0 <= offset <= span - k:
            raise ValueError("invalid start")
        return range(self.split + offset, self.split + offset + k)


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first*cos-second*sin, second*cos+first*sin), dim=-1)


class Block(nn.Module):
    def __init__(self, shape, private, hidden):
        super().__init__()
        d, kv = shape.width, shape.kv_heads * shape.dim
        self.attn_norm = nn.RMSNorm(d, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(d, eps=1e-5)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2*kv, bias=False) if private else None
        self.out = nn.Linear(d, d, bias=False)
        self.gate_up = nn.Linear(d, 2*hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)


class ReaderLM(nn.Module):
    def __init__(self, shape, shared):
        super().__init__()
        self.s, self.shared = shape, shared
        kv = shape.kv_heads * shape.dim
        self.embed = nn.Embedding(shape.vocab, shape.width)
        self.blocks = nn.ModuleList()
        for i in range(shape.layers):
            private = not shared or i < shape.split
            # One global KV projection replaces 18 private projections. Reassign the
            # other 17 pairs to the FFNs of the last 17 Readers.
            ff = 3*shape.width
            if shared and i > shape.split:
                ff += round(2*kv/3)
            self.blocks.append(Block(shape, private, ff))
        self.bank_proj = nn.Linear(shape.width, 2*kv, bias=False) if shared else None
        self.final = nn.RMSNorm(shape.width, eps=1e-5)
        inv = 10000 ** (-torch.arange(0, shape.dim, 2, dtype=torch.float32) / shape.dim)
        phase = torch.arange(shape.max_seq, dtype=torch.float32)[:, None] * inv
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for layer in (block.out, block.down):
                nn.init.normal_(layer.weight, std=0.02/math.sqrt(2*self.s.layers))

    def allocate(self, batch, capacity):
        if capacity > self.s.max_seq:
            raise ValueError("cache exceeds configured context")
        shape = (batch, self.s.kv_heads, capacity, self.s.dim)
        count = self.s.split+1 if self.shared else self.s.layers
        return [(self.embed.weight.new_empty(shape), self.embed.weight.new_empty(shape)) for _ in range(count)]

    def memory(self, proj, x, cos, sin, cache, idx, pos):
        b, t, _ = x.shape
        k, v = (a.reshape(b, t, self.s.kv_heads, self.s.dim).transpose(1, 2) for a in proj(x).chunk(2, -1))
        k = rotate(k, cos.to(k.dtype), sin.to(k.dtype))
        if cache is None:
            return k, v
        ck, cv = cache[idx]
        ck[:, :, pos:pos+t].copy_(k)
        cv[:, :, pos:pos+t].copy_(v)
        return ck[:, :, :pos+t], cv[:, :, :pos+t]

    def forward(self, ids, skip=(), cache=None, pos=0, last=False, *, router=None, last_reader_only=False,
                deep_positions=None, output_positions=None):
        s = self.s
        b, t = ids.shape
        if pos+t > s.max_seq or (pos and cache is None):
            raise ValueError("invalid sequence position")
        if (router is not None or last_reader_only) and not (self.shared and last):
            raise ValueError("Reader routing requires a shared cache and final-position logits")
        if last and output_positions is not None:
            raise ValueError("Choose explicit output positions or final-position logits")
        if deep_positions is not None and (not self.shared or skip or cache is not None or last
                                            or deep_positions.dtype != torch.bool or deep_positions.shape != ids.shape):
            raise ValueError("Per-position training routes require a full sequence of shared-bank Readers")
        x = self.embed(ids)
        cos, sin = self.cos[pos:pos+t], self.sin[pos:pos+t]
        mask = None
        if pos and t > 1:
            mask = torch.arange(pos+t, device=ids.device)[None, :] <= pos+torch.arange(t, device=ids.device)[:, None]
        bank = None
        for i, block in enumerate(self.blocks):
            norm = None
            if self.shared and i == s.split:
                norm = block.attn_norm(x)
                bank = self.memory(self.bank_proj, norm, cos, sin, cache, s.split, pos)
                if last_reader_only and t > 1:
                    # Readers have no cross-position dependency beyond the completed bank.
                    x, norm = x[:, -1:], norm[:, -1:]
                    cos, sin, t, mask = cos[-1:], sin[-1:], 1, None
                if router is not None:
                    decision = router(norm[:, -1])
                    if isinstance(decision, torch.Tensor):
                        if t != 1 or skip or decision.dtype != torch.bool or decision.shape != (b,):
                            raise ValueError("Batched routing requires one depth flag per final position")
                        deep_positions = decision[:, None]
                    else:
                        skip = decision
                if deep_positions is not None:
                    reader_input = x
            if deep_positions is not None and i == s.layers - s.keep_tail:
                # Middle Readers interact with other positions only through the fixed bank.
                x = torch.where(deep_positions[..., None], x, reader_input)
            if i in skip:
                if not s.split <= i < s.layers - s.keep_tail:
                    raise ValueError("only middle Readers may be skipped")
                if cache is not None and not self.shared:
                    raise ValueError("private-cache skip would leave missing history")
                continue
            norm = block.attn_norm(x) if norm is None else norm
            k, v = bank if block.kv is None else self.memory(block.kv, norm, cos, sin, cache, i, pos)
            q = block.q(norm).reshape(b, t, s.heads, s.dim).transpose(1, 2)
            q = rotate(q, cos.to(q.dtype), sin.to(q.dtype))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=(pos == 0 and t > 1),
                                                enable_gqa=s.heads != s.kv_heads)
            x = x + block.out(y.transpose(1, 2).reshape(b, t, s.width))
            g, u = block.gate_up(block.ffn_norm(x)).chunk(2, -1)
            x = x + block.down(F.silu(g) * u)
        if last:
            x = x[:, -1:]
        elif output_positions is not None:
            x = x.index_select(1, output_positions)
        return F.linear(self.final(x), self.embed.weight)
