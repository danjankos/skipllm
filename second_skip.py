"""Train and compare a second compression step on the shared KV suffix of Gemma 4."""

import argparse
import gzip
import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from depth_study import Sample, study_samples
from experiment import PROMPT, ROOT, cache_equal, runtime, write_json
from gemma_depth import GemmaDepth
from train_depth import corpus, distill, evaluate_router, manifest
from trained_depth import DistilledBlock, SharedGroup


@dataclass(frozen=True)
class Layout:
    source: tuple
    anchor: int
    fade: tuple
    tune18: bool = False


LAYOUTS = {
    "adjacent": Layout((18, 19, 20), 19, (18, 20)),
    "keep18": Layout((19, 20, 21), 19, (20, 21)),
    "tune18": Layout((19, 20, 21), 19, (20, 21), True),
    "keep19": Layout((20, 21, 22), 22, (20, 21)),
    # At slot 17, the live input block is the trained 15–17 student.
    "cycle": Layout((15, 16, 17, 18, 19), 19, (17, 18)),
}


class SecondSkip(DistilledBlock):
    def __init__(self, probe, first, layout):
        if tuple(probe.shared[:8]) != tuple(range(15, 23)):
            raise ValueError("Expected E2B-IT shared KV indices 15–22")
        if [i for i in range(15, 24) if probe.layers[i].self_attn.layer_type == "full_attention"] != [19]:
            raise ValueError("Unexpected attention pattern")
        self.probe = probe
        self.first = first
        self.layout = layout
        self.anchor = layout.anchor
        self.fade_layers = layout.fade

    def native_student(self):
        modules = {"skip2": self.probe.layers[self.anchor]}
        if self.layout.tune18:
            modules["kept18"] = self.probe.layers[18]
        return nn.ModuleDict(modules)

    def teacher_hidden(self, prepared):
        hidden = prepared.hidden
        for i in range(15, 23):
            hidden = self.probe.run_layer(prepared, hidden, i)
        return hidden

    def logits(self, prepared, hidden, score):
        for i in range(23, len(self.probe.layers)):
            hidden = self.probe.run_layer(prepared, hidden, i)
        return self.probe.project(hidden[:, score])[0]

    def first_only_logits(self, prepared, score):
        ple, kwargs = prepared.layer_inputs[17]
        hidden = self.first(prepared.hidden, ple, **kwargs)
        for i in range(18, len(self.probe.layers)):
            hidden = self.probe.run_layer(prepared, hidden, i)
        return self.probe.project(hidden[:, score])[0]

    def student_hidden(self, prepared, block, stage, alpha, *, train_master=False):
        hidden = prepared.hidden
        for i in range(17, 23):
            if i in self.fade_layers[: stage - 1]:
                continue
            fading = i == self.fade_layers[stage - 1]
            if fading and alpha == 0.0:
                continue
            ple, kwargs = prepared.layer_inputs[i]
            retained = i == self.anchor or (i == 18 and self.layout.tune18)
            if retained:
                module = block["skip2" if i == self.anchor else "kept18"]
            else:
                module = self.first if i == 17 else self.probe.layers[i]
            if train_master and retained:
                weights = {name: p.to(hidden.dtype) for name, p in module.named_parameters()}
                output = torch.func.functional_call(module, weights, (hidden, ple), kwargs)
            else:
                output = module(hidden, ple, **kwargs)
            if fading and alpha < 1.0:
                hidden = torch.lerp(hidden.float(), output.float(), alpha).to(hidden.dtype)
            else:
                hidden = output
        return hidden

    @contextmanager
    def fixed(self, block=None):
        # A missing second student selects the previously trained first-only baseline.
        faded = self.fade_layers if block is not None else ()
        with ExitStack() as stack:
            stack.enter_context(self.probe.skip_layers((15, 16, *faded)))
            if 17 not in faded:
                stack.enter_context(patch.object(self.probe.layers[17], "forward", self.first.forward))
            if block is not None:
                stack.enter_context(
                    patch.object(self.probe.layers[self.anchor], "forward", block["skip2"].forward)
                )
                if self.layout.tune18:
                    stack.enter_context(
                        patch.object(self.probe.layers[18], "forward", block["kept18"].forward)
                    )
            yield


def long_samples(base, tokenizer):
    path = min((base / "data/c4/en").glob("c4-validation.*.json.gz"))
    samples = []
    with gzip.open(path, "rt") as f:
        for row_id, line in enumerate(f):
            ids = tokenizer.encode(json.loads(line)["text"][:20000], add_special_tokens=True)
            if len(ids) >= 1025:
                samples.append(Sample("c4-validation", str(row_id), "evaluation", ids[:1025], 977))
                if len(samples) == 8:
                    break
    if len(samples) != 8:
        raise ValueError("Insufficient long C4 documents")
    return samples, path


@torch.inference_mode()
def measure(group, block, docs, *, omitted=()):
    probe = group.probe
    rows = []
    for sample in docs:
        ids = torch.tensor([sample.ids], device=probe.device)
        targets = ids[0, sample.prompt_length :]

        inputs = ids[:, :-1]
        teacher = probe.forward(inputs, logits_to_keep=len(targets)).logits[0]
        with probe.skip_layers(omitted) if omitted else group.fixed(block):
            student = probe.forward(inputs, logits_to_keep=len(targets)).logits[0]
        logp = teacher.float().log_softmax(-1)
        short_logp = student.float().log_softmax(-1)
        target_index = targets[:, None]
        rows.append(
            {
                "source": sample.source,
                "id": sample.identifier,
                "tokens": len(targets),
                "agreement": float((teacher.argmax(-1) == student.argmax(-1)).float().mean()),
                "kl": float((logp.exp() * (logp - short_logp)).sum(-1).mean()),
                "delta_nll": float((logp - short_logp).gather(1, target_index).mean()),
            }
        )
    n = sum(r["tokens"] for r in rows)
    result = {k: sum(r[k] * r["tokens"] for r in rows) / n for k in ("agreement", "kl", "delta_nll")}
    return {"tokens": n, **result, "documents": rows}


@torch.inference_mode()
def verify_and_time(group, block, tokenizer, *, compare_first=True):
    probe = group.probe
    ids = tokenizer(PROMPT * 40, return_tensors="pt").input_ids.to(probe.device)
    baseline = probe.forward(ids[:, :508]).past_key_values
    cache = probe.forward(ids[:, :508]).past_key_values
    restored = 0
    for pos in range(508, 520):
        token = ids[:, pos : pos + 1]
        ref = probe.forward(token, cache=baseline)
        baseline = ref.past_key_values
        if pos % 3:
            with group.fixed(block):
                out = probe.forward(token, cache=cache)
        else:
            out = probe.forward(token, cache=cache)
            if not torch.equal(out.logits, ref.logits):
                raise RuntimeError("Restored logits differ")
            restored += 1
        cache = out.past_key_values
        if not cache_equal(cache, baseline):
            raise RuntimeError("Decoder KV differs")
    times = []
    for length in (128, 1024):
        compressed = "two_groups" if compare_first else "fixed"
        samples = {"full": [], **({"first_only": []} if compare_first else {}), compressed: []}
        for rep in range(3):
            order = list(samples)
            for name in order[rep:] + order[:rep]:
                cache = probe.forward(ids[:, :length]).past_key_values
                with ExitStack() as stack:
                    if name != "full":
                        stack.enter_context(group.fixed(block if name == compressed else None))
                    for pos in range(length, length + 4):
                        cache = probe.forward(ids[:, pos : pos + 1], cache=cache).past_key_values
                    torch.cuda.synchronize(probe.device)
                    begin = perf_counter()
                    for pos in range(length + 4, length + 28):
                        cache = probe.forward(ids[:, pos : pos + 1], cache=cache).past_key_values
                    torch.cuda.synchronize(probe.device)
                    samples[name].append(1000 * (perf_counter() - begin) / 24)
        times.append(
            {
                "context": length,
                "ms_per_token": {k: median(v) for k, v in samples.items()},
                "speedup": median(a / b for a, b in zip(samples["full"], samples[compressed], strict=True)),
                "raw": samples,
            }
        )
    return {"restored_exact_steps": restored, "cache_equal_steps": 12, "timings": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=LAYOUTS)
    parser.add_argument("--parent-run", type=Path, default=ROOT / "results/e56-first-shared")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--route-cycle", action="store_true", help="Fit E6 to choose the full cycle or its single student"
    )
    opts = parser.parse_args()
    if opts.route_cycle and opts.layout != "cycle":
        parser.error("--route-cycle requires the cycle layout")
    parent = opts.parent_run.resolve()
    reg = json.loads((parent / "registration.json").read_text())
    args = argparse.Namespace(**{**reg["config"], "schedule": "cosine"})
    for key in ("model", "materials", "gsm8k", "humaneval"):
        setattr(args, key, Path(getattr(args, key)))
    torch.manual_seed(args.seed)
    probe, tokenizer = GemmaDepth.load(args.model, args.device, args.attention)
    probe.model.requires_grad_(False)
    pool, sources = corpus(args, tokenizer)
    old = [
        json.loads((ROOT / "results" / f).read_text())["study"]
        for f in ("e1-e4-sdpa.json", "e1-e4-refined-sdpa.json")
    ]
    excluded = {(s["source"], s["id"]) for study in old for s in study["samples"]}
    samples, bench_sources = study_samples(args, tokenizer, excluded)
    cal = [s for s in samples if s.split == "calibration"]
    test = [s for s in samples if s.split == "evaluation"]
    if any(
        manifest(v) != reg["documents"][k]
        for k, v in {**pool, "calibration": cal, "evaluation": test}.items()
    ):
        raise ValueError("Document split changed")
    if {**sources, **bench_sources} != reg["sources"]:
        raise ValueError("Corpus sources changed")
    first_path = parent / "skip-stage-2.safetensors"
    first = SharedGroup(probe).frozen_student(load_file(str(first_path)))
    layout = LAYOUTS[opts.layout]
    group = SecondSkip(probe, first, layout)
    out = opts.output
    out.mkdir(parents=True, exist_ok=True)
    long, path = long_samples(args.materials, tokenizer)
    with first_path.open("rb") as f:
        first_sha = hashlib.file_digest(f, "sha256").hexdigest()
    config = {
        "parent_run": str(parent),
        "first_sha256": first_sha,
        "layout": opts.layout,
        "source_layers": list(layout.source),
        "anchor": layout.anchor,
        "fade_layers": list(layout.fade),
        "tune18": layout.tune18,
        "teacher_boundary": 22,
        "training_config": reg["config"],
        "evaluation": manifest(test),
        "long_evaluation": manifest(long),
        "long_source": str(path),
    }
    checkpoint = out / "skip2.safetensors"
    if checkpoint.exists():
        old_reg = json.loads((out / "registration.json").read_text())
        if old_reg["experiment"] != config:
            raise ValueError("Output directory belongs to a different experiment")
    else:
        write_json(out / "registration.json", {"runtime": runtime(args, probe), "experiment": config})
        states, training = distill(args, group, pool, initial_reference=group.first_only_logits)
        write_json(out / "training.json", training)
        if len(states) != 2 or not training["stages"][-1]["improves_on_abrupt"]:
            raise RuntimeError("Stage did not pass the paired validation against untrained removal")
        save_file(states[-1], str(out / "skip2.tmp"))
        (out / "skip2.tmp").replace(checkpoint)
    block = group.frozen_student(load_file(str(checkpoint)))
    if opts.route_cycle:
        torch.manual_seed(args.seed)
        cycle = SharedGroup(probe, size=len(layout.source))
        evaluate_router(cycle, [block["skip2"]], [len(cycle.fade_layers)], pool["router"], cal, test, out)
        return
    result = {
        "evaluation": measure(group, block, test),
        "long_evaluation": measure(group, block, long),
        "execution": verify_and_time(group, block, tokenizer),
    }
    if opts.layout == "cycle":
        result["identity_cycle"] = measure(group, None, test, omitted=tuple(range(15, 20)))
        result["first_only_long"] = measure(group, None, long)
    write_json(out / "metrics.json", result)
    print(out, result["evaluation"]["kl"], flush=True)


if __name__ == "__main__":
    main()
