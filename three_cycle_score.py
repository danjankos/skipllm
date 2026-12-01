"""Blind answer extraction and paired reporting for the three-cycle study."""

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from answer_recovery import (
    answer_key,
    automatic,
    checked_reading,
    jsonlines,
    question_texts,
)

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results/three-cycles"
WORK = Path("/tmp/skipllm-three-20261127")
AUDIT = WORK / "blind"
REVIEWERS = ("luna", "math", "text")


def read(path):
    return json.loads(path.read_text())


def arms():
    registered = read(RUN / "study.json")
    return [
        *registered["raw"],
        *registered["trained"],
        "periodic4",
        "selector4",
        "periodic7",
        "selector7",
        "confidence",
    ]


def arm_files(partial):
    for panel, prefix in (("primary", ""), ("replication", "rep-"), ("fresh", "fresh-")):
        base = ROOT / (
            "results/adaptive-29/full35.json" if not prefix else "results/whole-block/rep-base35.json"
        )
        if panel != "fresh":
            yield panel, "full35", base
        panel_arms = read(RUN / "fresh-study.json")["arms"] if panel == "fresh" else arms()
        for arm in panel_arms:
            path = RUN / f"{prefix}{arm}.json"
            if path.exists() or not partial:
                yield panel, arm, path
            else:
                for shard in (WORK / panel).glob(f"{arm}.*.json"):
                    yield panel, arm, shard


def records(partial=False):
    for panel, arm, path in arm_files(partial):
        data = read(path)
        for r in data["records"]:
            (mode,) = r["modes"].values()
            yield panel, arm, r, mode, answer_key(r["id"], mode["text"])


def reviewed():
    previous = ROOT / "results/early-cycles/blind-readings.jsonl"
    out = {r["id"]: r for r in jsonlines(previous)}
    assigned = set()
    for path in sorted(AUDIT.glob("*-input.jsonl")):
        assigned.update(r["id"] for r in jsonlines(path))
    for path in sorted(AUDIT.glob("*-output.jsonl")):
        for r in jsonlines(path):
            if r["id"] not in assigned:
                raise ValueError("Unknown answer ID")
            out[r["id"]] = {**r, "source": "blind_luna"}
    adjudications = RUN / "reading-adjudications.jsonl"
    if adjudications.is_file():
        for row in jsonlines(adjudications):
            out[row["id"]] = {**row["decision"], "source":"blind_adjudication"}
    return out, assigned


def prepare(batch):
    AUDIT.mkdir(parents=True, exist_ok=True)
    out, assigned = reviewed()
    # Every newly assigned answer is redacted of experiment arm, gold and stop status.
    questions = question_texts(Path(read(ROOT / "results/front-three/data.json")["sources"]["gsm8k"]["path"]))
    rows = {}
    for _, _, r, m, k in records(partial=True):
        if k not in out and k not in assigned and automatic(m["text"]) is None:
            rows[k] = {"id": k, "question": questions[int(r["id"])], "output": m["text"]}
    pending = sorted(rows)
    for j, name in enumerate(REVIEWERS):
        path = AUDIT / f"{batch}-{name}-input.jsonl"
        with path.open("x") as f:
            for k in pending[j::3]:
                print(json.dumps(rows[k], ensure_ascii=False), file=f)
    print(f"{batch}: {len(pending)} newly assigned")


def score():
    from scipy.stats import beta

    path = RUN / "blind-readings.jsonl"
    old = {r["id"]: r for r in jsonlines(path)} if path.exists() else reviewed()[0]
    frozen = {}
    allrows = list(records())
    for panel, arm, r, m, k in allrows:
        v = old.get(k) or automatic(m["text"])
        if v is None:
            raise ValueError(f"Missing blind reading {k}")
        frozen[k] = {"id": k, "source": v.get("source", "rule"), **checked_reading({"id": k, **v}, m["text"])}
    with path.with_suffix(".tmp").open("w") as f:
        for k in sorted(frozen):
            print(json.dumps(frozen[k], ensure_ascii=False), file=f)
    path.with_suffix(".tmp").replace(path)
    counts = {}
    comparison = {}
    outcomes = {}
    teachers = {}
    for panel, arm, r, m, k in allrows:
        if arm == "full35":
            teachers[panel, int(r["id"])] = frozen[k]["answer"]
    with (RUN / "recovered-answers.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "arm",
                "question_id",
                "response_id",
                "model_answer",
                "basis",
                "gold",
                "correct",
                "teacher_agreement",
                "eos",
                "evidence",
            ]
        )
        for panel, arm, r, m, k in allrows:
            ans = frozen[k]["answer"]
            qid = int(r["id"])
            gold = Fraction(r["gold"])
            t = teachers[panel, qid]
            teacher = Fraction(t) if t is not None else None
            answer = Fraction(ans) if ans is not None else None
            correct = answer == gold
            outcomes[panel, arm, qid] = correct
            agree = answer is not None and answer == teacher
            values = counts.setdefault(panel, {}).setdefault(arm, Counter())
            values.update(
                n=1,
                correct=correct,
                teacher_agreement=agree,
                extracted=answer is not None,
                formula_correct=correct and frozen[k]["basis"] == "expression",
                steps=m["steps"],
                eos=m["eos"],
                gain=correct and teacher != gold,
                loss=not correct and teacher == gold,
            )
            for depth, count in m.get("depth_counts", {}).items():
                values["depth_sum"] += int(depth) * count
            w.writerow(
                [
                    panel,
                    arm,
                    qid,
                    k,
                    ans,
                    frozen[k]["basis"],
                    r["gold"],
                    int(correct),
                    int(agree),
                    m["eos"],
                    frozen[k]["evidence"],
                ]
            )
    for panel, arms_ in counts.items():
        comparison[panel] = {}
        for arm, c in arms_.items():
            n, g, l = c["n"], c["gain"], c["loss"]
            # Simultaneous one-sided Clopper-Pearson bounds for discordance frequencies.
            lo = beta.ppf(0.025, g, n - g + 1) if g else 0
            hi = beta.ppf(0.975, l + 1, n - l) if l < n else 1
            comparison[panel][arm] = {
                "delta_vs_native": (g - l) / n,
                "paired_lower95": lo - hi,
                "clears_margin": bool(lo - hi > -0.05),
            }
    routing_comparison = {}
    from scipy.stats import binomtest

    for panel in ("primary", "replication"):
        routing_comparison[panel] = {}
        for quota in (4, 7):
            panel_ids = read(RUN / "study.json")[panel + "_ids"]
            pairs = [
                (outcomes[panel, "selector" + str(quota), i], outcomes[panel, "periodic" + str(quota), i])
                for i in panel_ids
            ]
            gains = sum(a and not b for a, b in pairs)
            losses = sum(b and not a for a, b in pairs)
            routing_comparison[panel][str(quota)] = {
                "gains": gains,
                "losses": losses,
                "two_sided_mcnemar_exact": binomtest(gains, gains + losses).pvalue if gains + losses else 1.0,
            }
    (RUN / "math-summary.json").write_text(
        json.dumps(
            {"counts": counts, "paired": comparison, "selector_vs_periodic": routing_comparison}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", metavar="BATCH")
    args = p.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        score()
