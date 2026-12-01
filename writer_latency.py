"""Measure actual single-token cached decode in the unoptimized writer-bridge prototype."""

import random
from contextlib import nullcontext
from statistics import median
from time import perf_counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from writer_bridge import cache_fields, relocated
from writer_trial import conditional, save, token_ids, wiki


class MatrixCounts(TorchDispatchMode):
    def __init__(self):
        self.flops = 0
        self.operand_bytes = 0

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op == torch.ops.aten.linear.default:
            activation, weight = args[:2]
            self.flops += 2 * activation.numel() * weight.shape[0]
            self.operand_bytes += (
                activation.numel() * activation.element_size() + weight.numel() * weight.element_size()
            )
        elif op in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.addmm.default):
            a, b = args[1:3] if op == torch.ops.aten.addmm.default else args[:2]
            self.flops += 2 * a.numel() * b.shape[-1]
            self.operand_bytes += a.numel() * a.element_size() + b.numel() * b.element_size()
        return op(*args, **(kwargs or {}))


@torch.inference_mode()
def main():
    p = "models/Qwen3.5-2B"
    m = Qwen3_5ForConditionalGeneration.from_pretrained(
        p, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    ).eval()
    tok = AutoTokenizer.from_pretrained(p)
    layers = m.model.language_model.layers
    rng = random.Random(10423)
    modes = {
        "native": ((), 24),
        "compact16": ((16,), 16),
        "compact20": ((16,), 20),
        "spread20": ((16, 20), 20),
        "compact24": ((16,), 24),
        "spread24": ((16, 20), 24),
    }
    records = []
    counters = {}
    for j, (article, text) in enumerate(wiki("test", 7)):
        ids = token_ids(tok, text)
        times = {}
        for name in rng.sample(list(modes), len(modes)):
            sources, d = modes[name]
            with relocated(layers, 16, [d], sources=sources) if sources else nullcontext():
                ca = conditional(m, ids[:, :40]).past_key_values
                if j == 0:
                    counter = MatrixCounts()
                    with counter:
                        out = conditional(m, ids[:, 40:41], ca)
                    if counter.flops <= 0:
                        raise RuntimeError("No matrix projections were captured")
                    counters[name] = {
                        "executed_matrix_flops": counter.flops,
                        "matrix_operand_bytes": counter.operand_bytes,
                        "cache_tensor_bytes_at_41": sum(
                            v.numel() * v.element_size() for _, v in cache_fields(out.past_key_values)
                        ),
                    }
                    ca = conditional(m, ids[:, :40]).past_key_values
                torch.cuda.synchronize()
                start = perf_counter()
                for i in range(40, 72):
                    out = conditional(m, ids[:, i : i + 1], ca)
                    ca = out.past_key_values
                    out.logits.argmax(-1).item()
                torch.cuda.synchronize()
                times[name] = 1000 * (perf_counter() - start) / 32
        if j:
            records.append({"article": article, "decode_ms_per_token": times})
    save(
        "latency",
        {
            "gpu": torch.cuda.get_device_name(),
            "count_scope": "aten linear/mm/bmm/addmm only, includes LM head. Operand bytes count logical inputs per op, not physical HBM transfers.",
            "generation": "Forced identical sequences. Native or converted prefill excluded, B1; warmup per arm. GDN torch fallback.",
            "counters": counters,
            "records": records,
            "median_ms": {n: median(r["decode_ms_per_token"][n] for r in records) for n in modes},
        },
    )


if __name__ == "__main__":
    main()
