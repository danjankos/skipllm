"""Time the 20/35-layer policies on identical prompts with native prefill and greedy generation."""

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from safetensors.torch import load_file

from adaptive29_router import BudgetPolicy, ConfidencePolicy, route
from answer_recovery import answer_key
from check_trained_decode import WORKED_INSTRUCTION
from depth_study import read_rows
from experiment import write_json
from fixed_depth import FRONT_LAYOUTS, FixedPath
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl
from trained_depth import RiskRouter


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--replication-test",
        type=Path,
        metavar="GSM8K_TEST_ARROW",
        help="Time a fixed subset of the replication panel and record response fingerprints",
    )
    args = p.parse_args()
    run = Path("results/three-cycles")
    group_name = "three15-tail"
    weights = run / (group_name + "-mixed") / "student.safetensors"
    settings = json.loads((run / "selector/router.json").read_text())
    router_weights = run / "selector/router.safetensors"
    assert (
        digest(weights) == settings["checkpoint_sha256"]
        and digest(router_weights) == settings["router_sha256"]
    )
    probe, tok = GemmaDepth.load(args.model, "cuda:0", "sdpa")
    group = FixedPath(probe, FRONT_LAYOUTS[group_name])
    blocks = group.frozen_student(load_file(str(weights)))
    router = RiskRouter(probe.text.config.hidden_size).to(probe.device).eval()
    router.load_state_dict(load_file(str(router_weights)))
    rng = random.Random(92732)
    stem = "latency"
    if args.replication_test:
        stem = "latency-test"
        rows = read_rows(args.replication_test)
        panel_ids = json.loads((run / "study.json").read_text())["replication_ids"]
        sample = []
        for qid in rng.sample(panel_ids, 13):
            content = rows[qid]["question"] + "\n" + WORKED_INSTRUCTION
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            sample.append({"id": qid, "ids": prompt, "prompt_length": len(prompt)})
    else:
        docs = [
            r for r in read_jsonl(Path("results/front-three/corpus.jsonl")) if r["source"] == "gsm8k-train"
        ]
        sample = rng.sample(docs, 13)
    modes = ["full35", "fixed20", "selector7", "periodic7", "selector4", "periodic4", "confidence"]
    eos = probe.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    records = []
    for i, doc in enumerate(sample):
        ids = torch.tensor([doc["ids"][: doc["prompt_length"]]], device=probe.device)
        results = {}
        for name in rng.sample(modes, len(modes)):
            ctx = nullcontext()
            if name == "fixed20":
                ctx = group.fixed(blocks)
            elif name == "confidence":
                ctx = route(group, blocks, ConfidencePolicy(router, settings["confidence"]["threshold"]))
            elif name != "full35":
                q = int(name[-1])
                net = router if name.startswith("selector") else None
                pol = BudgetPolicy(
                    net, settings["thresholds"][str(q)], q, int(str(doc["id"]).split(":")[-1]) % 8, shallow=20
                )
                ctx = route(group, blocks, pol)
            torch.cuda.synchronize()
            start = perf_counter()
            cache = probe.forward(ids[:, :-1]).past_key_values
            token = ids[:, -1:]
            torch.cuda.synchronize()
            decode = perf_counter()
            generated = []
            with ctx:
                for steps in range(1, (1024 if i else 16) + 1):
                    out = probe.forward(token, cache=cache)
                    cache = out.past_key_values
                    token = out.logits[:, -1].argmax(-1, keepdim=True)
                    next_id = token.item()
                    stop = next_id in eos
                    if stop:
                        break
                    generated.append(next_id)
            torch.cuda.synchronize()
            end = perf_counter()
            reply = tok.decode(generated, skip_special_tokens=True)
            results[name] = {
                **({"text": reply} if args.replication_test else {}),
                "response_id": answer_key(doc["id"], reply),
                "steps": steps,
                "eos": stop,
                "total_seconds": end - start,
                "decode_ms_per_step": 1000 * (end - decode) / steps,
            }
        if i:
            records.append({"id": doc["id"], "modes": results})
            write_json(run / (stem + "-progress.json"), records)
    summary = {}
    for name in modes:
        rows = [r["modes"][name] for r in records]
        summary[name] = {
            "total_steps": sum(r["steps"] for r in rows),
            "total_seconds": sum(r["total_seconds"] for r in rows),
            "median_ms_per_token": median(r["decode_ms_per_step"] for r in rows),
            "median_paired_question_speedup": median(
                r["modes"]["full35"]["total_seconds"] / r["modes"][name]["total_seconds"] for r in records
            ),
        }
    write_json(
        run / (stem + ".json"),
        {
            "gpu": torch.cuda.get_device_name(),
            "seed": 92732,
            "summary": summary,
            "description": "Native prefill plus free greedy decode through EOS or 1024, B1, warm model, one 16-step warmup per arm",
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
