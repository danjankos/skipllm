"""Paired batch-one free generation with path prefill on the same math prompts."""

import json
import random
from contextlib import nullcontext
from statistics import median
from time import perf_counter

import torch
from safetensors.torch import load_file

from experiment import ROOT, write_json
from fixed_depth import FRONT_LAYOUTS, LAYOUTS, FixedPath
from front_three_data import MODEL
from front_three_data import RUN as PARENT
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl
from whole_block import Intervention


@torch.inference_mode()
def main():
    run = ROOT / "results/whole-block"
    probe, _ = GemmaDepth.load(MODEL, "cuda:0", "sdpa")
    models = {}
    for name, layout, path in (
        ("static32", LAYOUTS["late6"], PARENT / "late6-mixed"),
        ("drop30-cycle", FRONT_LAYOUTS["drop30-cycle"], run / "drop30-cycle-mixed"),
    ):
        group = FixedPath(probe, layout)
        weights = path / "student.safetensors"
        if digest(weights) != json.loads((path / "training.json").read_text())["weights_sha256"]:
            raise ValueError("Timing weights mismatch")
        models[name] = group, group.frozen_student(load_file(str(weights)))
    rows = [r for r in read_jsonl(PARENT / "corpus.jsonl") if r["source"] == "gsm8k-train"]
    rng = random.Random(92732)
    selected = rng.sample(rows, 13)
    modes = ["full35", "static32", "drop30-cycle"]
    eos = probe.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    records = []
    for i, row in enumerate(selected):
        ids = torch.tensor([row["ids"][: row["prompt_length"]]], device=probe.device)
        result = {"train_id": row["id"], "prompt_tokens": ids.shape[1], "modes": {}}
        for name in rng.sample(modes, len(modes)):
            ctx = nullcontext()
            if name == "static32":
                ctx = Intervention((30, 31, 32), (33,)).apply(probe, models[name][1])
            elif name == "drop30-cycle":
                group, blocks = models[name]
                ctx = group.fixed(blocks)
            with ctx:
                torch.cuda.synchronize()
                start = perf_counter()
                cache = probe.forward(ids[:, :-1]).past_key_values
                torch.cuda.synchronize()
                decode = perf_counter()
                token = ids[:, -1:]
                for steps in range(1, (1024 if i else 16) + 1):
                    out = probe.forward(token, cache=cache)
                    cache = out.past_key_values
                    token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    stopped = token.item() in eos
                    if stopped:
                        break
                torch.cuda.synchronize()
                end = perf_counter()
            result["modes"][name] = {
                "steps": steps,
                "eos": stopped,
                "total_seconds": end - start,
                "prefill_seconds": decode - start,
                "decode_ms_per_step": 1000 * (end - decode) / steps,
            }
        if i:
            records.append(result)
    summary = {}
    for name in modes:
        samples = [r["modes"][name] for r in records]
        summary[name] = {
            "median_decode_ms_per_step": median(s["decode_ms_per_step"] for s in samples),
            "total_seconds": sum(s["total_seconds"] for s in samples),
            "total_steps": sum(s["steps"] for s in samples),
            "median_paired_question_speedup_vs_full": median(
                r["modes"]["full35"]["total_seconds"] / r["modes"][name]["total_seconds"] for r in records
            ),
        }
    write_json(
        run / "latency-free.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "seed": 92732,
            "description": "12 training prompts, sequential batch-one greedy, path prefill, synchronized compute incl EOS, max 1024; tokenization and model load excluded",
            "summary": summary,
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
