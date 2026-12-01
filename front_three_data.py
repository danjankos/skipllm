"""Build a shared sequence of gold/teacher pairs for the first-three-cycle experiment."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from experiment import ROOT, write_json
from math_budget import math_corpus
from teacher_rollouts import digest, read_jsonl, write_jsonl

RUN = ROOT / "results/front-three"
MODEL = ROOT / "models/gemma-4-E2B-it"
TOTAL_LIMIT = 1280
GENERAL_COUNT = 2491


def teacher_final_length(row, tokenizer):
    reply = row["ids"][row["prompt_length"] :]
    field = row["completion"].rpartition("####")[2].strip()
    if not field:
        raise ValueError(f"Empty answer field on row {row['id']}")
    for start in range(len(reply) - 2, -1, -1):
        tail = tokenizer.decode(reply[start:-1], skip_special_tokens=True).strip()
        if tail == field or ("####" in tail and tail.rpartition("####")[2].strip() == field):
            return len(reply) - start
    raise ValueError(f"Cannot locate final field of row {row['id']}")


def matched_positions(length, count):
    """Include both endpoints when possible and always include the final token."""
    if not 1 <= count <= length:
        raise ValueError(f"Cannot score {count} of {length} tokens")
    if count == 1:
        return [length - 1]
    return [i * (length - 1) // (count - 1) for i in range(count)]


def main():
    base = json.loads((ROOT / "results/e56-first-shared/registration.json").read_text())
    args = argparse.Namespace(**base["config"])
    args.materials, args.gsm8k, args.router_docs = Path(args.materials), Path(args.gsm8k), 0
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    sequence, gold_lengths, sources = math_corpus(args, tokenizer, TOTAL_LIMIT, general_count=GENERAL_COUNT)
    first = ROOT / "results/teacher-rollouts"
    if (
        digest(first / "verified.jsonl")
        != json.loads((first / "summary.json").read_text())["verified_sha256"]
    ):
        raise ValueError("The original accepted rollout shard changed")
    shards = [first / "verified.jsonl", RUN / "extended-rollouts/verified.jsonl"]
    teacher = {}
    for shard in shards:
        for row in read_jsonl(shard):
            if row["id"] in teacher or len(row["ids"]) > TOTAL_LIMIT:
                raise ValueError("Duplicate or over-length teacher solution")
            teacher[row["id"]] = row
    records = []
    used = set()
    scored = 0
    max_total = {"gold": 0, "mixed": 0}
    for sample in sequence:
        p = sample.prompt_length
        ids = sample.ids
        row = {"source": sample.source, "id": sample.identifier, "prompt_length": p, "ids": ids}
        n = len(ids) - p
        mixed_len = len(ids)
        if sample.source == "gsm8k-train":
            final = gold_lengths[sample.identifier]
            row["final_count"] = final
            if sample.identifier in teacher:
                alt = teacher[sample.identifier]
                if alt["prompt_length"] != p or alt["ids"][:p] != ids[:p]:
                    raise ValueError(f"Teacher prompt differs on {sample.identifier}")
                used.add(sample.identifier)
                alt_ids = alt["ids"]
                alt_len = len(alt_ids) - p
                alt_final = teacher_final_length(alt, tokenizer)
                body_count = min(n - final, alt_len - alt_final)
                final_count = min(final, alt_final)
                for name, length, end in (
                    ("gold_positions", n, final),
                    ("mixed_positions", alt_len, alt_final),
                ):
                    row[name] = matched_positions(length - end, body_count) + [
                        length - end + i for i in matched_positions(end, final_count)
                    ]
                row.update(alt_reply=alt_ids[p:], final_count=final_count)
                mixed_len = len(alt_ids)
                n = body_count + final_count
        scored += n
        max_total["gold"] = max(max_total["gold"], len(ids))
        max_total["mixed"] = max(max_total["mixed"], mixed_len)
        records.append(row)
    if used != teacher.keys() or len(records) != 4 * GENERAL_COUNT:
        raise ValueError("Training rows and teacher trajectory IDs do not align")
    target = RUN / "corpus.jsonl"
    write_jsonl(target, records)
    write_json(
        RUN / "data.json",
        {
            "sources": {**base["sources"], **sources},
            "teacher_shards": {str(s): digest(s) for s in shards},
            "corpus_sha256": digest(target),
            "max_total_tokens": max_total,
            "total_token_limit": TOTAL_LIMIT,
            "documents": len(records),
            "gsm8k_unique": len(gold_lengths),
            "general_documents": GENERAL_COUNT,
            "matched_teacher_solutions": len(used),
            "vocabulary_targets_per_arm": scored,
        },
    )
    print(
        len(records),
        "documents;",
        len(used),
        "matched teacher responses;",
        scored,
        "vocabulary targets",
        flush=True,
    )


if __name__ == "__main__":
    main()
