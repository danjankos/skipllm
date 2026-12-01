"""Filter independently checkable MathQA training equations and build a matched continuation."""

import ast
import json
import operator
import random
import re
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from transformers import AutoTokenizer

from depth_study import read_rows
from experiment import ROOT, write_json
from front_three_data import MODEL, matched_positions
from front_three_data import RUN as PARENT
from math_budget import encode_math_row
from teacher_rollouts import digest, read_jsonl, write_jsonl

RUN = ROOT / "results/adaptive-29"
ARCHIVE_SHA = "7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a"
OPERATIONS = {
    "add": ("+", operator.add),
    "subtract": ("-", operator.sub),
    "multiply": ("×", operator.mul),
    "divide": ("÷", operator.truediv),
}


def equations(formula):
    steps = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.Name) and re.fullmatch(r"const_\d+", node.id):
            return Fraction(int(node.id[6:]))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in OPERATIONS
            and len(node.args) == 2
            and not node.keywords
        ):
            raise ValueError("unsupported formula")
        a, b = map(visit, node.args)
        op, fn = OPERATIONS[node.func.id]
        value = fn(a, b)
        steps.append(f"{a} {op} {b} = {value}")
        return value

    value = visit(ast.parse(formula, mode="eval").body)
    return value, steps


class QuestionFilter:
    def __init__(self):
        self.grams = []
        self.index = defaultdict(list)
        self.exact = set()

    def add(self, question, *, check):
        words = re.findall(r"[a-z]+|#", re.sub(r"\d+(?:[.,]\d+)*", "#", question.lower()))
        key = " ".join(words)
        grams = set(zip(words, words[1:], words[2:], words[3:]))
        if check:
            if key in self.exact or not grams:
                return False
            counts = Counter(i for g in grams for i in self.index[g])
            if any(
                overlap >= 0.60 * (len(grams) + len(self.grams[i]) - overlap) for i, overlap in counts.items()
            ):
                return False
        self.exact.add(key)
        for g in grams:
            self.index[g].append(len(self.grams))
        self.grams.append(grams)
        return True


def main():
    rng = random.Random(82712)
    archive = RUN / "sources/MathQA.zip"
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected MathQA archive")
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read("train.json"))
    meta = json.loads((PARENT / "data.json").read_text())
    filt = QuestionFilter()
    for name in ("gsm8k", "gsm8k_train"):
        src = meta["sources"][name]
        if digest(Path(src["path"])) != src["sha256"]:
            raise ValueError("Unexpected GSM8K split")
        for row in read_rows(Path(src["path"])):
            filt.add(row["question"], check=False)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    stop = tok.convert_tokens_to_ids("<turn|>")
    accepted = []
    provenance = []
    reasons = Counter()
    for i in indices:
        r = data[i]
        opts = re.split(r"(?:^|\s*,\s*)[a-e]\s*\)\s*", str(r["options"]))[1:]
        if len(opts) != 5 or r["correct"] not in list("abcde"):
            continue
        raw = opts["abcde".index(r["correct"])].strip()
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
            continue
        question = r["Problem"].strip()
        if re.search(r"\b(following|choices|options)\b", question, re.IGNORECASE):
            continue
        try:
            val, steps = equations(r["annotated_formula"])
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            continue
        if val != Fraction(raw) or not 2 <= len(steps) <= 12:
            continue
        if not filt.add(question, check=True):
            reasons["overlap"] += 1
            continue
        sol = "\n".join(steps) + "\n#### " + raw
        doc, final = encode_math_row({"question": question, "answer": sol}, i, tok, stop)
        if len(doc.ids) > 1280:
            continue
        accepted.append(
            {
                "source": "mathqa-train",
                "id": str(i),
                "ids": doc.ids,
                "prompt_length": doc.prompt_length,
                "final_count": final,
            }
        )
        provenance.append(
            {
                "id": i,
                "question": question,
                "category": r["category"],
                "formula": r["annotated_formula"],
                "solution": sol,
            }
        )
        if len(accepted) == 1024:
            break
    if len(accepted) != 1024:
        raise ValueError("Too few verified math questions")
    original = read_jsonl(PARENT / "corpus.jsonl")
    gsm = [r for r in original if r["source"] == "gsm8k-train"]
    common = rng.sample(gsm, 1024)
    ids = {r["id"] for r in common}
    controls = rng.sample([r for r in gsm if r["id"] not in ids and "alt_reply" not in r], 1024)
    corpora = {"replay": [], "new": []}
    scored = 0
    for shared, old, new in zip(common, controls, accepted, strict=True):
        pair = [dict(old), dict(new)]
        lengths = [len(r["ids"]) - r["prompt_length"] for r in pair]
        body = min(n - r["final_count"] for n, r in zip(lengths, pair, strict=True))
        end = min(r["final_count"] for r in pair)
        for n, r in zip(lengths, pair, strict=True):
            b = n - r["final_count"]
            pos = matched_positions(b, body) + [b + j for j in matched_positions(n - b, end)]
            r.update(alt_reply=r["ids"][r["prompt_length"] :], mixed_positions=pos, final_count=end)
        shared_first = rng.choice([True, False])
        for arm, r in zip(corpora, pair, strict=True):
            corpora[arm].extend([shared, r] if shared_first else [r, shared])
        scored += body + end + len(shared.get("mixed_positions", shared["ids"][shared["prompt_length"] :]))
    for k, v in corpora.items():
        write_jsonl(RUN / f"{k}-data.jsonl", v)
    write_jsonl(RUN / "mathqa-verified.jsonl", provenance)
    write_json(
        RUN / "continuation-data.json",
        {
            "source": "https://math-qa.github.io/math-QA/data/MathQA.zip",
            "sha256": ARCHIVE_SHA,
            "split": "train",
            "new_questions": 1024,
            "shared_old_questions": 1024,
            "scored_tokens_per_arm": scored,
            "exclusions": dict(reasons),
            "categories": dict(Counter(r["category"] for r in provenance)),
            "data_hashes": {k: digest(RUN / f"{k}-data.jsonl") for k in corpora},
        },
    )
    print(scored, "targets per arm", flush=True)


if __name__ == "__main__":
    main()
