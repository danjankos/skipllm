"""Summarize the writer trial using frozen gold-blind readings for generated math."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from answer_recovery import answer_key, automatic, checked_reading, jsonlines

RUN = Path("results/writer-trial")
WORK = Path("/tmp/skipllm-three-20261127/writer-blind")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    rows = json.loads((RUN / "generation.json").read_text())
    texts = {answer_key(r["id"], r["text"]): r for r in rows if r["task"] == "math"}
    if args.prepare:
        WORK.mkdir(exist_ok=True)
        unknown = [k for k in sorted(texts) if automatic(texts[k]["text"]) is None]
        for j, reviewer in enumerate(("luna", "math", "text")):
            with (WORK / f"{reviewer}-input.jsonl").open("w") as f:
                for k in unknown[j::3]:
                    r = texts[k]
                    print(
                        json.dumps(
                            {"id": k, "question": r["prompt"], "output": r["text"]}, ensure_ascii=False
                        ),
                        file=f,
                    )
        print("Distinct math texts", len(texts), "for review", len(unknown))
        return
    frozen = RUN / "blind-math.jsonl"
    if frozen.exists():
        readings = {r["id"]: r for r in jsonlines(frozen)}
    else:
        readings = {k: {"id": k, **a} for k, r in texts.items() if (a := automatic(r["text"])) is not None}
        for who in ("luna", "math", "text"):
            for row in jsonlines(WORK / f"{who}-output.jsonl"):
                if row["id"] in readings:
                    raise ValueError("Duplicate blind answer")
                readings[row["id"]] = row
    if set(readings) != set(texts):
        raise ValueError("Missing or changed reading")
    readings = {k: {"id": k, **checked_reading(row, texts[k]["text"])} for k, row in readings.items()}
    with frozen.open("w") as f:
        for k in sorted(readings):
            print(json.dumps(readings[k], ensure_ascii=False), file=f)
    task_counts = {}
    for r in rows:
        c = task_counts.setdefault(r["arm"], {}).setdefault(r["task"], Counter())
        c.update(
            n=1, eos=r["eos"], steps=r["steps"], summed_repeat_4gram_fraction=r["repeated_4gram_fraction"]
        )
        if r["task"] == "math":
            ans = readings[answer_key(r["id"], r["text"])]["answer"]
            c.update(
                correct=ans is not None and Fraction(ans) == Fraction(r["gold"]), extracted=ans is not None
            )
        elif r["gold"] is not None:
            c.update(correct=r["correct"])
    out = RUN / "task-summary.json"
    out.write_text(json.dumps(task_counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
