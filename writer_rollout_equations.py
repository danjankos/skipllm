"""Count directly verifiable one-operation equalities in archived W8 generations."""

import operator
import re
from collections import Counter

from writer_followup import read, save
from writer_kv23 import RUN
from writer_rollout_digits import archived_w8

INTEGER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
EQUATION = re.compile(
    rf"\s*({INTEGER})\s*(\+|-|−|\*|×|÷|/|\\times|\\cdot|\\div)\s*"
    rf"({INTEGER})\s*=\s*({INTEGER})\s*"
)
# Each capture must be an entire delimited math span or an entire line.
MATH = re.compile(
    r"\$\$([^$\n]*)\$\$|\$([^$\n]*)\$|\\\(([^\n]*?)\\\)|\\\[([^\n]*?)\\\]|<<([^<>\n]*)>>"
)
OPS = {
    "+": operator.add,
    "-": operator.sub,
    "−": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    r"\times": operator.mul,
    r"\cdot": operator.mul,
}


def extract(text):
    spans = {}
    for m in MATH.finditer(text):
        index = next(i for i, s in enumerate(m.groups(), 1) if s is not None)
        spans[m.start(index)] = m[index]
    for line in re.finditer(r"[^\n]+", text):
        spans.setdefault(line.start(), line[0])
    for start, s in sorted(spans.items()):
        m = EQUATION.fullmatch(s)
        if not m:
            continue
        a, b, c = (int(m[i].replace(",", "")) for i in (1, 3, 4))
        op = m[2]
        if op in OPS:
            value = OPS[op](a, b)
        elif b and a % b == 0:
            value = a // b
        else:
            continue
        yield {
            "offset": start + m.start(1),
            "equation": m[0].strip(),
            "stated": c,
            "computed": value,
        }


def run():
    totals, errors = {}, {}
    for split in ("retention-long", "coverage-dev"):
        rows = read(RUN / (split + "-scores.json"))["rows"]["W8"]
        for i, row in rows.items():
            stats = totals.setdefault((split, row["correct"]), Counter())
            raw = archived_w8(split, i)
            assert (
                raw["id"] == int(i) and raw["steps"] - int(raw["eos"]) == row["tokens"]
            )
            found = list(extract(raw["text"]))
            false = [r for r in found if r["stated"] != r["computed"]]
            stats["questions"] += 1
            stats["with_equation"] += bool(found)
            stats["with_false_equation"] += bool(false)
            stats["equations"] += len(found)
            stats["false_equations"] += len(false)
            if false:
                errors[i] = {
                    "split": split,
                    "w8_final_correct": row["correct"],
                    "equations": false,
                }
    pooled = {
        str(ok): sum(
            (v for (_, correct), v in totals.items() if ok == correct), Counter()
        )
        for ok in (True, False)
    }
    save(
        RUN / "rollout-equations.json",
        {
            "protocol": "Exploratory coverage scan on all W8 generations in the two 512-question GSM8K panels. Independently evaluate fully delimited or standalone signed integer A op B = C. Exact integer division only. A false literal identity may be hypothetical or subsequently corrected; missing identities carry no label for reasoning correctness.",
            "panels": {
                f"{split}/{correct}": v for (split, correct), v in totals.items()
            },
            "pooled": pooled,
            "flagged": errors,
        },
    )


if __name__ == "__main__":
    run()
