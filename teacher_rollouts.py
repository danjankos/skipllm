"""Audit the training manifest and generate verifiable full-depth teacher rollouts on GSM8K train."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

SEED = 67201
SOURCE = "gsm8k-train"
DEFAULT_REG = Path("results/math-budget/late6/step-3072/registration.json")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_jsonl(path, records):
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def numeric_stats(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    return {
        "n": len(values),
        "sum": sum(values),
        **{
            label: values[round(q * (len(values) - 1))]
            for label, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1))
        },
    }


def prepare(opts):
    from transformers import AutoTokenizer

    from check_trained_decode import WORKED_INSTRUCTION
    from depth_study import read_rows
    from experiment import write_json
    from math_budget import encode_math_row
    from train_depth import manifest

    out = opts.output
    out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(opts.registration.read_text())
    train_path = Path(reg["sources"]["gsm8k_train"]["path"])
    test_path = Path(reg["sources"]["gsm8k"]["path"])
    if (
        digest(train_path) != reg["sources"]["gsm8k_train"]["sha256"]
        or digest(test_path) != reg["sources"]["gsm8k"]["sha256"]
    ):
        raise ValueError("GSM8K files differ from the training registration")
    train, test = read_rows(train_path), read_rows(test_path)
    tokenizer = AutoTokenizer.from_pretrained(opts.model, local_files_only=True)
    stop = tokenizer.convert_tokens_to_ids("<turn|>")
    docs = reg["documents"]["distill"]
    previous = {int(d["id"]): d for d in docs if d["source"] == SOURCE}

    def normalize(q):
        return " ".join(q.casefold().split())

    excluded = {normalize(row["question"]) for row in test}
    chosen = {}
    counts = Counter()
    indices = list(range(len(train)))
    random.Random(reg["fixed_path"]["seed"] + 70).shuffle(indices)
    for i in indices:
        row = train[i]
        key = normalize(row["question"])
        if key in excluded:
            counts["matches_test"] += 1
            continue
        encoded = encode_math_row(row, i, tokenizer, stop)
        if encoded is None:
            counts["invalid_gold"] += 1
            continue
        doc, _ = encoded
        if key in chosen:
            counts["duplicate"] += 1
            # Training prefers the first length-eligible occurrence of each question.
            if len(chosen[key].ids) <= 320 or len(doc.ids) > 320:
                continue
        chosen[key] = doc
    examples = {int(d.identifier): d for d in chosen.values()}
    if any(manifest([examples[i]])[0] != v for i, v in previous.items()):
        raise ValueError("Reconstructed training examples differ from the saved manifest")
    groups = {"trained": list(previous), "eligible_unused": [], "over320_unused": []}
    for i, d in examples.items():
        if i not in previous:
            groups["eligible_unused" if len(d.ids) <= 320 else "over320_unused"].append(i)

    def profile(indices):
        steps, ops = [], Counter()
        for i in indices:
            expressions = re.findall(r"<<(.*?)>>", train[i]["answer"])
            steps.append(len(expressions))
            for sign in "+-*/":
                if any(sign in x.partition("=")[0] for x in expressions):
                    ops[sign] += 1
        return {
            "documents": len(indices),
            "prompt_tokens": numeric_stats([examples[i].prompt_length for i in indices]),
            "reply_tokens": numeric_stats(
                [len(examples[i].ids) - examples[i].prompt_length for i in indices]
            ),
            "total_tokens": numeric_stats([len(examples[i].ids) for i in indices]),
            "annotated_calculations": numeric_stats(steps),
            "at_least_five_calculations": sum(n >= 5 for n in steps),
            "questions_with_operator": dict(ops),
        }

    excluded_ids = set()
    if opts.exclude_plan:
        prior = json.loads(opts.exclude_plan.read_text())
        if prior["source"] != SOURCE or prior["train_sha256"] != reg["sources"]["gsm8k_train"]["sha256"]:
            raise ValueError("Excluded plan uses a different question source")
        excluded_ids.update(prior["question_ids"])
    rng = random.Random(opts.seed)
    prompts = []
    for group, n in (
        ("eligible_unused", opts.eligible_count),
        ("over320_unused", opts.long_count),
    ):
        pool = sorted(set(groups[group]) - excluded_ids)
        if n > len(pool):
            raise ValueError(f"Requested {n} {group} prompts, but only {len(pool)} are available")
        ids = rng.sample(pool, n)
        for i in ids:
            doc = examples[i]
            prompts.append(
                {
                    "id": i,
                    "source": SOURCE,
                    "stratum": group,
                    "question": train[i]["question"],
                    "prompt_ids": doc.ids[: doc.prompt_length],
                }
            )
    rng.shuffle(prompts)
    prompt_file = out / "prompts.jsonl"
    if prompt_file.exists() and read_jsonl(prompt_file) != prompts:
        raise ValueError("The output directory already contains a different question set")
    write_jsonl(prompt_file, prompts)
    source_profiles = {}
    for source in sorted({d["source"] for d in docs}):
        subset = [d for d in docs if d["source"] == source]
        source_profiles[source] = {k: numeric_stats([d[k] for d in subset]) for k in ("tokens", "scored")}
    audit = {
        "registered_run": str(opts.registration),
        "train_rows": len(train),
        "test_rows": len(test),
        "excluded_rows": dict(counts),
        "deduplicated_valid_questions": len(examples),
        "sources": source_profiles,
        "groups": {k: profile(v) for k, v in groups.items()},
    }
    write_json(out / "data-audit.json", audit)
    plan = {
        "seed": opts.seed,
        "source": SOURCE,
        "existing_math_rows": len(previous),
        "question_counts": dict(Counter(p["stratum"] for p in prompts)),
        "question_ids": [p["id"] for p in prompts],
        **({"excluded_plan_sha256": digest(opts.exclude_plan)} if opts.exclude_plan else {}),
        "prompt_sha256": digest(out / "prompts.jsonl"),
        "train_sha256": digest(train_path),
        "instruction": WORKED_INSTRUCTION,
        "teacher": "original full-depth Gemma 4 E2B-IT",
        "weights_sha256": digest(opts.model / "model.safetensors"),
        "generation": "one greedy trajectory per question, EOS or 512 generated tokens",
        "max_new_tokens": 512,
        "acceptance": "terminated at a model EOS and final #### field parses as gold numeric answer",
        "original_training_length_limit": 320,
    }
    plan_path = out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The output directory already contains a different rollout plan")
    write_json(plan_path, plan)
    print(json.dumps({k: v["documents"] for k, v in audit["groups"].items()}), flush=True)


def generate(opts):
    import fcntl
    from contextlib import contextmanager
    from time import perf_counter

    import torch
    import transformers
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    out = opts.output
    plan = json.loads((out / "plan.json").read_text())
    prompt_path = out / "prompts.jsonl"
    if (
        digest(prompt_path) != plan["prompt_sha256"]
        or digest(opts.model / "model.safetensors") != plan["weights_sha256"]
    ):
        raise ValueError("Teacher weights or prompts do not match the registered run")
    prompts = read_jsonl(prompt_path)
    if [p["id"] for p in prompts] != plan["question_ids"]:
        raise ValueError("Incorrect prompt identifiers")
    pad_tokenizer = AutoTokenizer.from_pretrained(opts.model, local_files_only=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        opts.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    ).eval()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    pad_id = pad_tokenizer.pad_token_id

    @contextmanager
    def locked():
        with (out / ".generation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    with locked(), torch.inference_mode():
        runtime_path = out / "runtime.json"
        runtime = {
            "teacher_sha256": plan["weights_sha256"],
            "prompt_sha256": plan["prompt_sha256"],
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "hip": torch.version.hip,
            "dtype": "bfloat16",
            "attention": "sdpa",
            "batch_size": opts.batch_size,
            "eos_token_ids": eos,
            "pad_token_id": pad_id,
            "max_new_tokens": plan["max_new_tokens"],
            "do_sample": False,
        }
        if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
            raise ValueError("Use the original settings to resume this run")
        runtime_path.write_text(json.dumps(runtime, indent=2) + "\n")
        raw = out / "raw.jsonl"
        results = read_jsonl(raw) if raw.exists() else []
        if [r["id"] for r in results] != [p["id"] for p in prompts[: len(results)]]:
            raise ValueError("Partial output does not match the registered prefix")
        for start in range(len(results), len(prompts), opts.batch_size):
            batch = prompts[start : start + opts.batch_size]
            lengths = [len(p["prompt_ids"]) for p in batch]
            width = max(lengths)
            ids = torch.tensor(
                [[pad_id] * (width - n) + p["prompt_ids"] for p, n in zip(batch, lengths, strict=True)],
                device="cuda",
            )
            mask = torch.tensor([[0] * (width - n) + [1] * n for n in lengths], device="cuda")
            before = perf_counter()
            output = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=plan["max_new_tokens"],
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos,
            )
            sequences = output[:, width:].tolist()
            for p, seq in zip(batch, sequences, strict=True):
                stop = next((i for i, t in enumerate(seq) if t in eos), None)
                generated = seq if stop is None else seq[: stop + 1]
                results.append(
                    {
                        "id": p["id"],
                        "source": SOURCE,
                        "completion_ids": generated,
                        "text": pad_tokenizer.decode(
                            generated if stop is None else generated[:-1],
                            skip_special_tokens=True,
                        ),
                        "finish_reason": "length" if stop is None else "eos",
                    }
                )
            write_jsonl(raw, results)
            print(
                f"{len(results)}/{len(prompts)} trajectories, batch took {perf_counter() - before:.1f}s",
                flush=True,
            )


def verify(opts):
    from transformers import AutoTokenizer

    from check_trained_decode import number, worked_final_number
    from depth_study import read_rows
    from experiment import write_json

    out = opts.output
    plan = json.loads((out / "plan.json").read_text())
    runtime = json.loads((out / "runtime.json").read_text())
    reg = json.loads(opts.registration.read_text())
    source = Path(reg["sources"]["gsm8k_train"]["path"])
    prompts = read_jsonl(out / "prompts.jsonl")
    results = read_jsonl(out / "raw.jsonl")
    if (
        digest(source) != plan["train_sha256"]
        or digest(out / "prompts.jsonl") != plan["prompt_sha256"]
        or runtime["prompt_sha256"] != plan["prompt_sha256"]
        or runtime["teacher_sha256"] != plan["weights_sha256"]
    ):
        raise ValueError("Mismatched rollout inputs or provenance")
    if [r["id"] for r in results] != plan["question_ids"] or len(set(plan["question_ids"])) != len(results):
        raise ValueError("Incomplete or duplicated trajectories")
    tokenizer = AutoTokenizer.from_pretrained(opts.model, local_files_only=True)
    rows = read_rows(source)
    verified, audit = [], []
    previously_used = {int(d["id"]) for d in reg["documents"]["distill"] if d["source"] == SOURCE}
    for prompt, r in zip(prompts, results, strict=True):
        i = r["id"]
        if i != prompt["id"] or i in previously_used or prompt["question"] != rows[i]["question"]:
            raise ValueError(f"Train question or split does not match for row {i}")
        tokens = r["completion_ids"]
        if not tokens or len(tokens) > plan["max_new_tokens"]:
            raise ValueError(f"Invalid completion length for row {i}")
        eos = tokens[-1] in runtime["eos_token_ids"]
        if (
            set(tokens[:-1]).intersection(runtime["eos_token_ids"])
            or r["finish_reason"] != ("eos" if eos else "length")
            or (not eos and len(tokens) != plan["max_new_tokens"])
        ):
            raise ValueError(f"Inconsistent stop condition for row {i}")
        text = tokenizer.decode(tokens[:-1] if eos else tokens, skip_special_tokens=True)
        if text != r["text"]:
            raise ValueError(f"Token and decoded text mismatch for row {i}")
        gold = number(rows[i]["answer"].rsplit("####", 1)[-1])
        parsed = worked_final_number(text)
        reason = (
            "length" if not eos else "format" if parsed is None else "wrong" if parsed != gold else "accepted"
        )
        ids = prompt["prompt_ids"] + tokens
        if reason == "accepted":
            verified.append(
                {
                    "source": "gsm8k-train-teacher",
                    "id": str(i),
                    "split": "distill",
                    "question": prompt["question"],
                    "completion": text,
                    "gold": str(gold),
                    "prompt_length": len(prompt["prompt_ids"]),
                    "ids": ids,
                    "fits_320": len(ids) <= 320,
                }
            )
        audit.append(
            {
                "id": i,
                "stratum": prompt["stratum"],
                "reason": reason,
                "gold": str(gold),
                "parsed": None if parsed is None else str(parsed),
                "generated_tokens": len(tokens),
                "total_tokens": len(ids),
            }
        )
    write_jsonl(out / "verified.jsonl", verified)
    write_json(
        out / "verification.json",
        {
            "counts": dict(Counter(r["reason"] for r in audit)),
            "by_stratum": {
                s: dict(Counter(r["reason"] for r in audit if r["stratum"] == s))
                for s in sorted({r["stratum"] for r in audit})
            },
            "verified_total_tokens": numeric_stats([len(r["ids"]) for r in verified]),
            "verified_fits_320": sum(r["fits_320"] for r in verified),
            "records": audit,
        },
    )
    print(len(verified), "verified of", len(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "generate", "verify"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path, default=DEFAULT_REG)
    parser.add_argument(
        "--exclude-plan",
        type=Path,
        help="During preparation exclude questions already present in this rollout plan",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--eligible-count",
        type=int,
        default=48,
        help="Prepare this many unused questions with gold length at most 320",
    )
    parser.add_argument(
        "--long-count",
        type=int,
        default=16,
        help="Prepare this many unused questions with gold length above 320",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Question sampling seed for prepare")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.eligible_count < 0 or args.long_count < 0 or args.eligible_count + args.long_count == 0:
        parser.error("question counts must be nonnegative and include at least one question")
    {"prepare": prepare, "generate": generate, "verify": verify}[args.stage](args)
