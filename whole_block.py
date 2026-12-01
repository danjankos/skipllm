"""Frozen interventions on the shared-KV cycles of Gemma 4 E2B."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch

from fixed_depth import MULTI_MASKS


@dataclass(frozen=True)
class Intervention:
    skipped: tuple[int, ...]
    distilled: tuple[int, ...] = ()
    muted_residual: str | None = None

    @contextmanager
    def apply(self, probe, students):
        with ExitStack() as stack:
            stack.enter_context(probe.skip_layers(self.skipped))
            for i in self.distilled:
                stack.enter_context(patch.object(probe.layers[i], "forward", students[str(i)].forward))
            if self.muted_residual:
                # Zero exactly the addend. Other branches and the native layer scalar still run.
                for i in range(25, 29):
                    norm = getattr(probe.layers[i], self.muted_residual)
                    stack.enter_context(patch.object(norm, "forward", torch.zeros_like))
            yield



LATE_SKIPPED = (30, 31, 32)
ARMS = {
    **{"raw-" + name: Intervention(mask) for name, mask in MULTI_MASKS.items()},
    "zero15": Intervention(tuple(range(15, 20))),
    "zero20": Intervention(tuple(range(20, 25))),
    "zero15-24": Intervention(tuple(range(15, 25))),
    "sw15": Intervention(tuple(range(15, 19))),
    "sw20": Intervention(tuple(range(20, 24))),
    "fa19": Intervention((19,)),
    "fa24": Intervention((24,)),
    "other32": Intervention((25, 26, 27), (28,)),
    "zero25": Intervention(tuple(range(25, 30))),
    "zero30": Intervention(tuple(range(30, 35))),
    "mixedzero25": Intervention((*range(25, 30), *LATE_SKIPPED), (33,)),
    "mixedzero30": Intervention((25, 26, 27, *range(30, 35)), (28,)),
    "sw25": Intervention(tuple(range(25, 29))),
    "sw30": Intervention(tuple(range(30, 34))),
    "fa29": Intervention((29,)),
    "fa34": Intervention((34,)),
    "native28only": Intervention((25, 26, 27, *LATE_SKIPPED), (33,)),
    "allAstudent28": Intervention(LATE_SKIPPED, (28, 33)),
    "mute-attention": Intervention(LATE_SKIPPED, (33,), "post_attention_layernorm"),
    "mute-ffn": Intervention(LATE_SKIPPED, (33,), "post_feedforward_layernorm"),
    "mute-ple": Intervention(LATE_SKIPPED, (33,), "post_per_layer_input_norm"),
    **{f"omit{i}": Intervention((i, *LATE_SKIPPED), (33,)) for i in range(25, 29)},
}


@torch.inference_mode()
def verify(model, output, masks=("zero25", "zero30")):
    from collections import Counter

    from experiment import cache_equal, shared_equal, write_json
    from gemma_depth import GemmaDepth

    probe, tok = GemmaDepth.load(model, "cuda:0", "sdpa")
    sentence = tok.encode("A train travels 40 miles each hour. How far does it go in three hours?")
    schedule = [arm for name in masks for arm in (name, name, "full")]
    length = 510 + len(schedule)
    seq = torch.tensor([(sentence * (length // len(sentence) + 1))[:length]], device=probe.device)
    base = probe.forward(seq[:, :510])
    varied = probe.forward(seq[:, :510])
    prefill_checks = {}
    for name in masks:
        mask = ARMS[name]
        with ExitStack() as stack:

            def unexpected(module, args):
                raise RuntimeError("A removed sublayer ran during prefill")

            for i in mask.skipped:
                for module in (probe.layers[i].self_attn, probe.layers[i].mlp):
                    stack.enter_context(module.register_forward_pre_hook(unexpected))
            stack.enter_context(mask.apply(probe, {}))
            pruned = probe.forward(seq[:, :510])
        if not cache_equal(base.past_key_values, pruned.past_key_values) or not shared_equal(
            base.shared_kv_states, pruned.shared_kv_states
        ):
            raise RuntimeError(f"Path prefill changed donor KV for {name}")
        prefill_checks[name] = {"tokens": 510, "omitted": mask.skipped, "equal_kv": True}
    trace = []
    for pos, arm in enumerate(schedule, 510):
        token = seq[:, pos : pos + 1]
        base = probe.forward(token, cache=base.past_key_values)
        seen = {k: Counter() for k in ("self_attn", "mlp")}
        intervention = ARMS.get(arm, Intervention(()))
        expected = set(probe.shared).difference(intervention.skipped)
        with ExitStack() as stack:
            for i in probe.shared:
                for k, observed in seen.items():

                    def count(module, args, *, i=i, observed=observed):
                        observed[i] += 1

                    stack.enter_context(getattr(probe.layers[i], k).register_forward_pre_hook(count))
            stack.enter_context(intervention.apply(probe, {}))
            varied = probe.forward(token, cache=varied.past_key_values)
        if any(counts != Counter(expected) for counts in seen.values()):
            raise RuntimeError(f"Unexpected attention or FFN execution on {arm}")
        if not cache_equal(base.past_key_values, varied.past_key_values) or not shared_equal(
            base.shared_kv_states, varied.shared_kv_states
        ):
            raise RuntimeError(f"KV mismatch on {arm}")
        equal = torch.equal(base.logits, varied.logits)
        if arm == "full" and not equal:
            raise RuntimeError("Native logits differed on recovery")
        trace.append(
            {
                "pos": pos,
                "path": arm,
                "ran_attention_and_ffn": sorted(expected),
                "equal_kv": True,
                "equal_to_full_logits": equal,
            }
        )
    write_json(
        output,
        {
            "gpu": torch.cuda.get_device_name(),
            "kv_donors": probe.donors,
            "first_shared_index": probe.shared[0],
            "window": probe.text.config.sliding_window,
            "prefill_checks": prefill_checks,
            "layers": {
                str(i): {
                    "type": probe.layers[i].self_attn.layer_type,
                    "shared_kv": probe.layers[i].self_attn.is_kv_shared_layer,
                    "query_projection_shape": list(probe.layers[i].self_attn.q_proj.weight.shape),
                    "ffn_gate_shape": list(probe.layers[i].mlp.gate_proj.weight.shape),
                    "layer_scalar": probe.layers[i].layer_scalar.item(),
                }
                for i in sorted({i for name in masks for i in ARMS[name].skipped})
            },
            "trace": trace,
        },
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Trace executed layers and verify shared KV across whole-cycle skips"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--masks",
        nargs="+",
        choices=("zero15", "zero20", "zero15-24", "zero25", "zero30"),
        default=("zero25", "zero30"),
    )
    args = parser.parse_args()
    verify(args.model, args.output, args.masks)
