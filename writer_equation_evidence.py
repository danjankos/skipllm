"""Identify explicit requested or alternative integer equations in unassisted generations."""

import ast
import re
from collections import Counter
from itertools import pairwise

from writer_equation_training import DESIGN, ROOT, terms
from writer_followup import read, save
from writer_rollout_equations import MATH
from writer_task_policy import sha

DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
LITERAL = re.compile(rf"[+-]?{DIGITS}")
ARITHMETIC = re.compile(r"[\d,\s()+-]+")
MAX_SIDE = 100


def integer_terms(node, sign=1):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [sign * node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return integer_terms(
            node.operand, sign * (-1 if isinstance(node.op, ast.USub) else 1)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return integer_terms(node.left, sign) + integer_terms(
            node.right, sign * (-1 if isinstance(node.op, ast.Sub) else 1)
        )
    raise ValueError("Only integer addition and subtraction have signed operand lists")


def explicit(text):
    spans = {}
    for m in MATH.finditer(text):
        g = next(i for i, s in enumerate(m.groups(), 1) if s is not None)
        spans[m.start(g)] = m[g]
    for line in re.finditer(r"[^\n]+", text):
        spans.setdefault(line.start(), line[0])
    for offset, raw in sorted(spans.items()):
        if "=" not in raw:
            continue
        expr = (
            raw.strip().replace("−", "-").replace(r"\left", "").replace(r"\right", "")
        )
        parts = expr.split("=")
        for left, right in pairwise(parts):
            left = left.strip()
            right = right.strip()
            if not (
                0 < len(left) <= MAX_SIDE
                and len(right) <= 25
                and ARITHMETIC.fullmatch(left)
                and all(
                    re.fullmatch(DIGITS, chunk) for chunk in re.findall(r"[\d,]+", left)
                )
                and LITERAL.fullmatch(right)
            ):
                continue
            try:
                ops = integer_terms(ast.parse(left.replace(",", ""), mode="eval").body)
            except (SyntaxError, ValueError):
                continue
            if len(ops) not in (2, 3):
                continue
            yield {
                "offset": offset,
                "evidence": raw,
                "terms": sorted(ops),
                "stated": int(right.replace(",", "")),
                "computed": sum(ops),
            }


def run():
    cfg = read(DESIGN)
    scores = read(ROOT / "scores.json")
    detail = {}
    totals = {}
    for p in ("direct", "transfer"):
        detail[p] = {}
        totals[p] = {}
        for a, rows in scores[p].items():
            cases = {}
            counts = Counter()
            for q in cfg["panels"][p]:
                i = q["id"]
                r = read(ROOT / "raw" / p / a / (i + ".json"))
                answer = rows[i]
                target = sorted(terms(q["kind"], q["numbers"], q["alternate"]))
                opp = sorted(terms(q["kind"], q["numbers"], not q["alternate"]))
                assert sum(target) != sum(opp)
                matches = []
                for hit in explicit(r["text"]):
                    if hit["terms"] not in (target, opp):
                        continue
                    assert r["text"].startswith(hit["evidence"], hit["offset"])
                    matches.append({**hit, "requested": hit["terms"] == target})
                has_true = any(
                    v["requested"] and v["computed"] == v["stated"] for v in matches
                )
                has_false = any(
                    v["requested"] and v["computed"] != v["stated"] for v in matches
                )
                has_other = any(not v["requested"] for v in matches)
                ok = bool(answer["correct"])
                for k, val in {
                    "total": True,
                    "wrong_final": not ok,
                    "requested_printed": has_true or has_false,
                    "requested_and_evaluated_correctly": has_true,
                    "requested_with_false_equality": has_false,
                    "wrong_final_despite_correct_requested_equality": not ok
                    and has_true,
                    "wrong_final_with_false_requested_equality": not ok and has_false,
                    "wrong_final_with_alternate_equality": not ok and has_other,
                }.items():
                    counts[k] += val
                if matches:
                    cases[i] = {
                        "final": answer["answer"],
                        "correct": ok,
                        "matches": matches,
                    }
            detail[p][a] = cases
            totals[p][a] = dict(counts)
    save(
        ROOT / "written-equalities.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "totals": totals,
            "evidence": detail,
            "protocol": "Exploratory lower-bound count, independent of final-answer grading. Scan complete lines or delimited math spans and adjacent equals-delimited sides for an explicit two- or three-term +/- expression and a stated integer. Match the signed operand multiset exactly to the question's target or its other question. Textual and multi-step derivations can be missed; a line can be hypothetical or subsequently corrected. One generation may contain several incompatible lines.",
        },
    )


if __name__ == "__main__":
    run()
