"""Distill fixed shared-KV paths directly from the original Gemma 4 E2B-IT weights."""

import argparse
import json
import math
import random
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from depth_study import read_rows, study_samples
from experiment import ROOT, runtime, write_json
from gemma_depth import GemmaDepth
from second_skip import long_samples, measure, verify_and_time
from train_depth import corpus, export_block, inputs, kl, manifest
from trained_depth import DistilledBlock


@dataclass(frozen=True)
class Layout:
    students: tuple
    boundaries: tuple
    waves: tuple


LAYOUTS = {
    "keep18": Layout((17, 19), (17, 21), ((15,), (16,), (20,), (21,))),
    "tune18": Layout((17, 18, 19), (17, 21), ((15,), (16,), (20,), (21,))),
    "cycle": Layout((19,), (19,), ((15,), (16,), (17,), (18,))),
    "late6": Layout((28, 33), (28, 33), ((30,), (25, 31), (26, 32), (27,))),
    "late8": Layout((29, 34), (29, 34), ((25, 30), (26, 31), (27, 32), (28, 33))),
    "spread8": Layout((18, 23, 28, 33), (18, 23, 28, 33), ((16, 25), (17, 27), (21, 30), (22, 32))),
    "late12": Layout((24, 29, 34), (24, 29, 34), ((20, 25, 30), (21, 26, 31), (22, 27, 32), (23, 28, 33))),
}
FADE, HOLD = 128, 64

FRONT_LAYOUTS = {
    "front-sliding": Layout((18, 23, 28), (18, 23, 28), ((15, 20, 25), (16, 21, 26), (17, 22, 27))),
    "back-sliding": Layout((23, 28, 33), (23, 28, 33), ((20, 25, 30), (21, 26, 31), (22, 27, 32))),
    "front-cycle": Layout(tuple(range(25, 30)), (29,), tuple((i,) for i in range(15, 25))),
    "front-single": Layout((29,), (29,), tuple((i,) for i in range(15, 29))),
    "drop15-cycle": Layout(tuple(range(20, 25)), (34,), tuple((i,) for i in range(15, 20))),
    "drop20-cycle": Layout(tuple(range(25, 30)), (34,), tuple((i,) for i in range(20, 25))),
    "drop20-cycle-prev": Layout(tuple(range(15, 20)), (34,), tuple((i,) for i in range(20, 25))),
    "drop25-cycle": Layout(tuple(range(30, 35)), (34,), tuple((i,) for i in range(25, 30))),
    "drop30-cycle": Layout(tuple(range(25, 30)), (34,), tuple((i,) for i in range(30, 35))),
}

# Zero-based masks, including the global attention blocks at 19, 24 and 34.
MULTI_MASKS = {
    "single19": tuple(range(19, 25)),
    "two20-tail": (*range(20, 25), *range(30, 35)),
    "literal19-tail": (*range(19, 25), *range(30, 35)),
    "three15-tail": (*range(15, 25), *range(30, 35)),
}
FRONT_LAYOUTS.update({
    name: Layout(tuple(range(25, 30)), (34,), tuple((i,) for i in mask))
    for name, mask in MULTI_MASKS.items()
})

# Retained neighbours of the first deleted span. For a span starting at 15
# only the last writer's post-write FFN is trainable on the left.
FLANK_BASES = {
    "15": ("drop15-cycle", (14,)),
    "20": ("drop20-cycle", tuple(range(15, 20))),
    "25": ("drop25-cycle", tuple(range(20, 25))),
    "15-24": ("front-cycle", (14,)),
    "19": ("single19", tuple(range(15, 19))),
    "20tail": ("two20-tail", tuple(range(15, 20))),
    "19tail": ("literal19-tail", tuple(range(15, 19))),
    "3": ("three15-tail", (14,)),
}
for flank, (base_name, before) in FLANK_BASES.items():
    base_layout = FRONT_LAYOUTS[base_name]
    for side, trainable in (("before", before), ("both", before + base_layout.students)):
        FRONT_LAYOUTS[f"flank{flank}-{side}"] = Layout(trainable, base_layout.boundaries, base_layout.waves)
FRONT_LAYOUTS["flank20-split5"] = Layout((17, 18, 27, 28, 29), (34,), FRONT_LAYOUTS["drop20-cycle"].waves)

MIXED_CYCLE_LAYOUTS = {
    "mixed-drop25": Layout((33, 34), (34,), ((25, 26, 27, 30, 31, 32), (28,), (29,))),
    "mixed-drop30": Layout((28, 29), (34,), ((25, 26, 27, 30, 31, 32), (33,), (34,))),
}


class FixedPath(DistilledBlock):
    def __init__(self, probe, layout):
        self.probe = probe
        self.layout = layout
        self.wave = {layer: w for w, layers in enumerate(layout.waves) for layer in layers}
        if set(layout.students) & self.wave.keys() or len(self.wave) != sum(map(len, layout.waves)):
            raise ValueError("Student and faded layer indices must be distinct")
        self.donor_ffn = probe.shared[0] - 1
        if self.donor_ffn in layout.students:
            if self.donor_ffn not in probe.donors.values():
                raise ValueError("Expected the last prefix block to be a KV donor")
            probe.capture_last_writer = True
        if not ((set(layout.students) - {self.donor_ffn}) | set(layout.boundaries) | self.wave.keys()) <= set(probe.shared):
            raise ValueError("Fixed paths may only modify the shared KV suffix")

    def student_module(self, index):
        layer = self.probe.layers[index]
        return layer.mlp if index == self.donor_ffn else layer

    def native_student(self):
        return nn.ModuleDict({str(i): self.student_module(i) for i in self.layout.students})

    def forward(self, prepared, score, *, students=None, wave=0, alpha=1.0):
        hidden = prepared.hidden
        if students is not None and self.donor_ffn in self.layout.students:
            args, kwargs = prepared.last_writer_inputs
            kwargs = {**kwargs, "shared_kv_states": dict(kwargs["shared_kv_states"])}
            params = {f"mlp.{n}": p.to(hidden.dtype) for n, p in students[str(self.donor_ffn)].named_parameters()}
            hidden = torch.func.functional_call(self.probe.layers[self.donor_ffn], params, args, kwargs)
        boundaries = []
        for index in self.probe.shared:
            layer_wave = self.wave.get(index)
            if students is not None and layer_wave is not None and layer_wave <= wave:
                weight = alpha if layer_wave == wave else 0.0
            else:
                weight = 1.0
            if weight > 0:
                if students is not None and index in self.layout.students:
                    module = students[str(index)]
                    ple, kwargs = prepared.layer_inputs[index]
                    params = {name: p.to(hidden.dtype) for name, p in module.named_parameters()}
                    out = torch.func.functional_call(module, params, (hidden, ple), kwargs)
                else:
                    out = self.probe.run_layer(prepared, hidden, index)
                hidden = (
                    out if weight == 1 else torch.lerp(hidden.float(), out.float(), weight).to(hidden.dtype)
                )
            if index in self.layout.boundaries:
                boundaries.append(hidden)
        return self.probe.project(hidden, score)[0], boundaries

    @contextmanager
    def fixed(self, students):
        with ExitStack() as stack:
            stack.enter_context(self.probe.skip_layers(tuple(self.wave)))
            for index in self.layout.students:
                stack.enter_context(
                    patch.object(self.student_module(index), "forward", students[str(index)].forward)
                )
            yield


@torch.no_grad()
def validation(group, docs, students, wave, alpha):
    divergence = 0.0
    tokens = 0
    for doc in docs:
        prepared, score, targets = inputs(group, doc)
        ref, _ = group.forward(prepared, score)
        out, _ = group.forward(prepared, score, students=students, wave=wave, alpha=alpha)
        divergence += kl(ref.float().log_softmax(-1), out).sum().item()
        tokens += len(targets)
    return divergence / tokens


def train(group, pool, lr, output):
    students = group.new_student()
    optimizer = torch.optim.AdamW(students.parameters(), lr=lr, weight_decay=0, fused=True)
    period = FADE + HOLD
    waves = len(group.layout.waves)
    if len(pool["distill"]) != period * waves:
        raise ValueError("Expected one training document per optimizer update")
    initial = validation(group, pool["validation"][:2], students, 0, 1.0)
    if initial != 0:
        raise RuntimeError(f"Student initialization diverges from the original model: {initial}")
    best_kl, best_state = math.inf, None
    history = []
    for step, doc in enumerate(pool["distill"]):
        wave, offset = divmod(step, period)
        phase = min(1.0, offset / (FADE - 1))
        alpha = (1 + math.cos(math.pi * phase)) / 2
        with torch.no_grad():
            prepared, score, _ = inputs(group, doc)
            ref, teacher_hidden = group.forward(prepared, score)
            logp = ref.float().log_softmax(-1)
        optimizer.zero_grad(set_to_none=True)
        out, student_hidden = group.forward(prepared, score, students=students, wave=wave, alpha=alpha)
        local_losses = [
            ((s.float() - t.float()).square().mean(-1) / t.float().square().mean(-1).clamp_min(1e-6)).mean()
            for s, t in zip(student_hidden, teacher_hidden, strict=True)
        ]
        loss = kl(logp, out).mean() + torch.stack(local_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(students.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if offset + 1 == period or (wave == waves - 1 and offset + 1 == FADE):
            val = validation(group, pool["validation"], students, wave, alpha)
            history.append({"step": step + 1, "wave": wave + 1, "alpha": alpha, "validation_kl": val})
            print(output.name, history[-1], flush=True)
            if wave == waves - 1 and val < best_kl:
                best_kl, best_state, best_step = val, export_block(students), step + 1
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    write_json(
        output / "training.json",
        {
            "initial_teacher_kl": initial,
            "validation": history,
            "selected_step": best_step,
            "selected_kl": best_kl,
            "trainable_parameters": sum(p.numel() for p in students.parameters()),
        },
    )
    tmp = output / "student.safetensors.tmp"
    save_file(best_state, str(tmp))
    tmp.replace(output / "student.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=LAYOUTS)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    data_reg = json.loads((ROOT / "results/e56-first-shared/registration.json").read_text())
    args = argparse.Namespace(**data_reg["config"])
    for key in ("model", "materials", "gsm8k", "humaneval"):
        setattr(args, key, Path(getattr(args, key)))
    torch.manual_seed(args.seed)
    probe, tokenizer = GemmaDepth.load(args.model, args.device, args.attention)
    probe.model.requires_grad_(False)
    pool, sources = corpus(args, tokenizer)
    previous = [
        json.loads((ROOT / f"results/{f}").read_text())["study"]
        for f in ("e1-e4-sdpa.json", "e1-e4-refined-sdpa.json")
    ]
    excluded = {(s["source"], s["id"]) for p in previous for s in p["samples"]}
    all_samples, bench_sources = study_samples(args, tokenizer, excluded)
    test = [s for s in all_samples if s.split == "evaluation"]
    docs = {
        k: manifest(v)
        for k, v in {"distill": pool["distill"], "validation": pool["validation"], "evaluation": test}.items()
    }
    sources.update(bench_sources)
    if sources != data_reg["sources"] or any(v != data_reg["documents"][k] for k, v in docs.items()):
        raise ValueError("Training or evaluation data differ from the registered comparison")
    # Allocate an unseen GSM8K panel before training or looking at any of these generations.
    excluded.update((s.source, s.identifier) for s in all_samples)
    candidates = [i for i in range(len(read_rows(args.gsm8k))) if ("gsm8k", str(i)) not in excluded]
    random.Random(46202).shuffle(candidates)
    docs["confirmation"] = [{"source": "gsm8k", "id": str(i)} for i in candidates[:24]]
    long, long_source = long_samples(args.materials, tokenizer)
    docs["long"] = manifest(long)
    layout = LAYOUTS[opts.layout]
    group = FixedPath(probe, layout)
    out = opts.output
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        "layout": opts.layout,
        **asdict(layout),
        "depth": len(probe.layers) - len(group.wave),
        "seed": args.seed,
        "fade_steps": FADE,
        "hold_steps": HOLD,
        "lr": args.lr,
        "initialization": "original native blocks",
        "loss": "teacher KL + mean boundary normalized MSE",
        "long_source": str(long_source),
        "confirmation_selection": "among arms omitting >=6 layers, most worked answers, then most layers omitted, then lowest validation KL",
    }
    registration = {
        "fixed_path": settings,
        "runtime": runtime(args, probe),
        "documents": docs,
        "sources": sources,
    }
    regpath = out / "registration.json"
    if regpath.exists():
        previous_reg = json.loads(regpath.read_text())
        if any(
            previous_reg[k] != json.loads(json.dumps(registration[k]))
            for k in ("fixed_path", "documents", "sources")
        ):
            raise ValueError("Output already registered with different inputs")
    else:
        write_json(regpath, registration)
    if not (out / "student.safetensors").exists():
        train(group, pool, args.lr, out)
    block = group.frozen_student(load_file(str(out / "student.safetensors")))
    with torch.inference_mode():
        ids = torch.tensor([test[0].ids], device=probe.device)
        expected, _ = group.forward(
            probe.prepare(ids), slice(-1, None), students=block, wave=len(layout.waves) - 1, alpha=0.0
        )
        with group.fixed(block):
            actual = probe.forward(ids).logits[0]
        if not torch.equal(expected, actual):
            raise RuntimeError("Native decode path disagrees with trained computation")
    write_json(
        out / "metrics.json",
        {
            "evaluation": measure(group, block, test),
            "untrained_same_mask": measure(group, block, test, omitted=tuple(group.wave)),
            "long_evaluation": measure(group, block, long),
            "execution": verify_and_time(group, block, tokenizer, compare_first=False),
        },
    )


if __name__ == "__main__":
    main()
