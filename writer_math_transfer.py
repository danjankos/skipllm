"""Paired native/W8 final-answer transfer on two local numeric BBH tasks."""

import ast
import hashlib
import operator
import random
from pathlib import Path

from writer_followup import read, save
from writer_kv23 import RUN, W8

SPLIT = "math-transfer"
DESIGN = RUN / "math-transfer-design.json"
TASKS = ("multistep_arithmetic_two", "object_counting")


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -arithmetic(node.operand)
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        return ops[type(node.op)](arithmetic(node.left), arithmetic(node.right))
    raise ValueError(f"Unexpected arithmetic node {type(node).__name__}")


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from writer_placement import MODEL, chat_ids

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    root = Path("../moetodense/data/eval/datasets/SaylorTwift/bbh")
    panel, gold, hashes = [], {}, {}
    rng = random.Random(27112766)
    for n, task in enumerate(TASKS):
        (path,) = sorted((root / task).glob("test-*.parquet"))
        hashes[task] = hashlib.sha256(path.read_bytes()).hexdigest()
        raw = pq.read_table(path, columns=["input", "target"]).to_pylist()
        assert len(raw) == len({r["input"] for r in raw}) == 250
        order = list(range(len(raw)))
        rng.shuffle(order)
        for index, i in enumerate(order):
            r = raw[i]
            qid = 250 * n + i
            question = r["input"].strip()
            answer = str(int(r["target"]))
            if n == 0:
                assert question.endswith("=") and arithmetic(
                    ast.parse(question[:-1].strip(), mode="eval").body
                ) == int(answer)
            # Exact site matching per item and near-equal distribution per task.
            slot = index * 13 % 32
            site = "local" if slot < 16 else "x570" if slot == 31 else "diamond"
            panel.append(
                {
                    "id": qid,
                    "task": task,
                    "source_index": i,
                    "question": question,
                    "ids": chat_ids(tok, question),
                    "site": site,
                }
            )
            gold[str(qid)] = answer
    rng.shuffle(panel)
    design = {
        SPLIT: panel,
        "arms": ["W0", "W8"],
        "parquet_sha256": hashes,
        "tasks": list(TASKS),
        "protocol": "Full published local test splits of two numeric BBH tasks. No training or model selection. Same calculation-permitted chat template, fixed 24 layers; greedily decode to EOS or 2048. Paired within task, identical device for both models. Compare W8 vs native final math correctness, report both task-specific gains/losses and 97.5% paired bootstrap intervals (Bonferroni for two comparisons). GSM8K reserved set remains sealed.",
    }
    if DESIGN.exists() and read(DESIGN) != design:
        raise ValueError("Transfer panel changed")
    save(DESIGN, design)
    save(RUN / "math-transfer-gold.json", gold)


def samples(partial):
    from answer_recovery import answer_key

    for q in read(DESIGN)[SPLIT]:
        for arm in ("W0", "W8"):
            p = RUN / SPLIT / arm / f"{q['id']}.json"
            if partial and not p.exists():
                continue
            r = read(p)
            assert (r["id"], r["site"], r["arm"], r["mode"], r["depth"]) == (
                q["id"],
                q["site"],
                arm,
                "own",
                24,
            )
            assert tuple(r["sources"]) == (() if arm == "W0" else W8)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield (
                q,
                r,
                answer_key(f"qwen-bbh-{q['task']}-{q['source_index']}", r["text"]),
            )


def summarize(results):
    import numpy as np

    from writer_followup_score import math_pair

    panel = read(DESIGN)[SPLIT]
    out = {}
    assert all({q["id"] for q in panel} == set(v) for v in results.values())
    for task in TASKS:
        ids = [q["id"] for q in panel if q["task"] == task]
        assert len(ids) == 250
        w, n = results["W8"], results["W0"]
        diff = np.array([int(w[i]["correct"]) - int(n[i]["correct"]) for i in ids])
        draws = (
            np.random.default_rng(27112767).choice(diff, (50000, len(ids))).mean(axis=1)
        )
        out[task] = {
            **math_pair(w, n, ids),
            "simultaneous95": np.quantile(draws, [0.0125, 0.9875]).tolist(),
            "native_only_ids": [
                i for i in ids if n[i]["correct"] and not w[i]["correct"]
            ],
            "w8_only_ids": [i for i in ids if w[i]["correct"] and not n[i]["correct"]],
            "truncated": {
                arm: sum(not v[i]["eos"] for i in ids) for arm, v in results.items()
            },
            "unresolved": {
                arm: sum(v[i]["answer"] is None for i in ids)
                for arm, v in results.items()
            },
        }
        if task == "multistep_arithmetic_two":
            by_op = {}
            for q in panel:
                if q["task"] == task:
                    expression = ast.parse(q["question"][:-1].strip(), mode="eval").body
                    by_op.setdefault(type(expression.op).__name__, []).append(q["id"])
            out[task]["exploratory_outer_operator"] = {
                op: math_pair(w, n, items) for op, items in by_op.items()
            }
    save(RUN / (SPLIT + "-scores.json"), {"tasks": out, "rows": results})


if __name__ == "__main__":
    prepare()
