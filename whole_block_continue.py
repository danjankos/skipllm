"""Anneal both remaining blocks of one late cycle out of the trained mixed 29-layer path."""

import argparse
import json
import math
from dataclasses import asdict
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiment import ROOT, runtime, write_json
from fixed_depth import LAYOUTS, MIXED_CYCLE_LAYOUTS, FixedPath
from front_three_data import MODEL
from front_three_data import RUN as PARENT
from front_three_train import backward
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl
from train_depth import export_block


class WarmCycle(FixedPath):
    def __init__(self, probe, layout, parent_students):
        super().__init__(probe, layout)
        self.retiring = layout.waves[1][0]
        self.retiring_block = parent_students[str(self.retiring)]

    def forward(self, prepared, score, *, students=None, wave=0, alpha=1.0):
        if students is None:
            return super().forward(prepared, score)
        # Before it fades out this position must execute the distilled parent weight.
        with patch.object(self.probe.layers[self.retiring], "forward", self.retiring_block.forward):
            return super().forward(prepared, score, students=students, wave=wave, alpha=alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=MIXED_CYCLE_LAYOUTS)
    name = parser.parse_args().layout
    out = ROOT / "results/whole-block" / name
    out.mkdir(parents=True, exist_ok=True)
    parent = PARENT / "late6-mixed"
    data = json.loads((PARENT / "data.json").read_text())
    weights = parent / "student.safetensors"
    corpus = PARENT / "corpus.jsonl"
    if (
        digest(weights) != json.loads((parent / "training.json").read_text())["weights_sha256"]
        or digest(corpus) != data["corpus_sha256"]
    ):
        raise ValueError("Parent or training data hash mismatch")
    torch.manual_seed(46201)
    probe, _ = GemmaDepth.load(MODEL, "cuda:0", "sdpa")
    probe.model.requires_grad_(False)
    parent_path = FixedPath(probe, LAYOUTS["late6"])
    old = parent_path.frozen_student(load_file(str(weights)))
    layout = MIXED_CYCLE_LAYOUTS[name]
    group = WarmCycle(probe, layout, old)
    students = group.new_student()
    surviving = str(layout.students[0])
    students[surviving].load_state_dict(old[surviving].state_dict())
    steps = 1536
    rows = read_jsonl(corpus)[: 2 * steps]
    if len(rows) != 2 * steps:
        raise ValueError("Insufficient training rows")
    with torch.no_grad():
        ids = torch.tensor([rows[0]["ids"][:32]], device=probe.device)
        prepared = probe.prepare(ids)
        expected, _ = parent_path.forward(
            prepared, slice(-1, None), students=old, wave=len(parent_path.layout.waves) - 1, alpha=0
        )
        actual, _ = group.forward(prepared, slice(-1, None), students=students, wave=1, alpha=1)
        if not torch.equal(expected, actual):
            raise RuntimeError("Warm start differs from parent mixed29")
    reg = json.loads((parent / "registration.json").read_text())
    reg["fixed_path"] = {
        **asdict(layout),
        "layout": name,
        "depth": 27,
        "parent_sha256": digest(weights),
        "data_sha256": data["corpus_sha256"],
        "updates": steps,
        "seed": 46201,
        "anneal_updates": 768,
        "fixed_path_updates": 768,
        "documents_per_update": 2,
        "peak_lr": 1.6e-5,
        "initial_parent_logit_parity": True,
    }
    reg["training_gpu"] = torch.cuda.get_device_name()
    reg["inference_defaults_from"] = "late6-mixed parent registration"
    reg["training_runtime"] = runtime(argparse.Namespace(model=MODEL, attention="sdpa"), probe)
    registration = out / "registration.json"
    if registration.exists():
        registered = json.loads(registration.read_text())["fixed_path"]
        if registered != json.loads(json.dumps(reg["fixed_path"])):
            raise ValueError("Existing continuation uses a different configuration")
    else:
        write_json(registration, reg)
    if (out / "training.json").exists():
        saved = json.loads((out / "training.json").read_text())
        if digest(out / "student.safetensors") != saved["weights_sha256"]:
            raise ValueError("Exported continuation differs from its training record")
        return
    opt = torch.optim.AdamW(students.parameters(), lr=1.6e-5, weight_decay=0, fused=True)
    for i in range(steps):
        wave = min(i // 384 + 1, 2)
        alpha = (1 + math.cos(math.pi * min(1, (i % 384) / 255))) / 2 if i < 768 else 0.0
        if i >= 768:
            opt.param_groups[0]["lr"] = 1.6e-5 * (0.2 + 0.4 * (1 + math.cos(math.pi * (i - 768) / 767)))
        opt.zero_grad(set_to_none=True)
        for row in rows[2 * i : 2 * i + 2]:
            backward(group, students, row, "mixed", wave, alpha)
        torch.nn.utils.clip_grad_norm_(students.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i == 0 or (i + 1) % 256 == 0:
            print(name, i + 1, "of", steps, flush=True)
    tmp = out / "student.safetensors.tmp"
    save_file(export_block(students), str(tmp))
    tmp.replace(out / "student.safetensors")
    write_json(
        out / "training.json",
        {
            "steps": steps,
            "documents": len(rows),
            "vocabulary_targets": sum(
                len(r.get("mixed_positions", r["ids"][r["prompt_length"] :])) for r in rows
            ),
            "trainable_parameters": sum(p.numel() for p in students.parameters()),
            "weights_sha256": digest(out / "student.safetensors"),
            "training_gpu": torch.cuda.get_device_name(),
        },
    )


if __name__ == "__main__":
    main()
