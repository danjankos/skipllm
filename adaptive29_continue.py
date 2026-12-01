"""Continue the frozen-depth mixed-29 checkpoint with matched old/new math data."""

import argparse
import json
import math

import torch
from safetensors.torch import load_file, save_file

from adaptive29_data import RUN
from adaptive29_router import WEIGHTS
from experiment import write_json
from fixed_depth import LAYOUTS, FixedPath
from front_three_data import MODEL
from front_three_train import backward
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl
from train_depth import export_block


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["new", "replay"])
    arm = p.parse_args().arm
    output = RUN / arm
    output.mkdir(exist_ok=True)
    manifest = json.loads((RUN / "continuation-data.json").read_text())
    data = RUN / f"{arm}-data.jsonl"
    parent = json.loads((WEIGHTS.parent / "training.json").read_text())
    if digest(data) != manifest["data_hashes"][arm] or digest(WEIGHTS) != parent["weights_sha256"]:
        raise ValueError("Dataset or initial checkpoint mismatch")
    rows = read_jsonl(data)
    steps = 1024
    if len(rows) != 2 * steps:
        raise ValueError("Incorrect budget")
    torch.manual_seed(82714)
    probe, _ = GemmaDepth.load(MODEL, "cuda:0", "sdpa")
    probe.model.requires_grad_(False)
    group = FixedPath(probe, LAYOUTS["late6"])
    students = group.new_student()
    students.load_state_dict(load_file(str(WEIGHTS)))
    opt = torch.optim.AdamW(students.parameters(), lr=8e-6, weight_decay=0, fused=True)
    reg = json.loads((WEIGHTS.parent / "registration.json").read_text())
    reg["fixed_path"] = {
        **reg["fixed_path"],
        "parent_weights_sha256": parent["weights_sha256"],
        "continuation_arm": arm,
        "continuation_steps": steps,
        "continuation_data_sha256": digest(data),
        "continuation_lr_peak": 8e-6,
        "continuation_lr_final": 2e-6,
    }
    write_json(output / "registration.json", reg)
    for i in range(steps):
        opt.param_groups[0]["lr"] = (2 + 3 * (1 + math.cos(math.pi * i / (steps - 1)))) * 1e-6
        opt.zero_grad(set_to_none=True)
        for row in rows[2 * i : 2 * i + 2]:
            backward(group, students, row, "mixed", len(group.layout.waves) - 1, 0.0)
        torch.nn.utils.clip_grad_norm_(students.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 256 == 0:
            print(arm, i + 1, flush=True)
    weights = output / "student.safetensors"
    tmp = weights.with_suffix(".tmp")
    save_file(export_block(students), str(tmp))
    tmp.replace(weights)
    write_json(
        output / "training.json",
        {
            "steps": steps,
            "vocabulary_targets": manifest["scored_tokens_per_arm"],
            "weights_sha256": digest(weights),
        },
    )


if __name__ == "__main__":
    main()
