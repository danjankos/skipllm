"""Gold-blind extraction, paired final-answer comparisons and decoding latency for E4B."""
import argparse
import csv
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np
from answer_recovery import answer_key, checked_reading, extract, jsonlines

RUN = Path(__file__).resolve().parent / "results/gemma-e4b-pilot"
BLIND = RUN / "readings"
REVIEWERS = ("answers", "math", "text")


def read(path):
    return json.loads(path.read_text())


def records():
    design = read(RUN / "design.json")
    ids = {panel: [r["id"] for r in rows] for panel, rows in design["panels"].items()}
    for path in sorted(RUN.glob("raw/*/*/*.json")):
        arm, panel = path.parent.name, path.parent.parent.name
        batch = read(path)
        offset = int(path.stem)
        if [r["id"] for r in batch] != ids[panel][offset:offset + 4]:
            raise ValueError(f"Unexpected question batch in {path}")
        for r in batch:
            yield panel, arm, r, answer_key("e4b-" + str(r["id"]), r["text"])


def prepare(batch):
    BLIND.mkdir(exist_ok=True)
    assigned = {r["id"] for p in BLIND.glob("*-input.jsonl") for r in jsonlines(p)}
    questions = {r["id"]: r["question"] for panel in read(RUN / "design.json")["panels"].values() for r in panel}
    pending = {key: {"id": key, "question": questions[r["id"]], "output": r["text"]}
               for _, _, r, key in records() if key not in assigned and extract(r) is None}
    for i, reviewer in enumerate(REVIEWERS):
        with (BLIND / f"{batch}-{reviewer}-input.jsonl").open("x") as f:
            for key in sorted(pending)[i::3]:
                print(json.dumps(pending[key], ensure_ascii=False), file=f)
    print("blind readings needed", len(pending))


def paired(outcomes, ids, left, right):
    diff = np.array([int(outcomes[right, idx]["correct"]) - int(outcomes[left, idx]["correct"]) for idx in ids])
    result = {"gained": int((diff > 0).sum()), "lost": int((diff < 0).sum()),
              "accuracy_delta_pp": 100 * diff.mean()}
    discordant = result["gained"] + result["lost"]
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(1 + min(result["gained"], result["lost"])))
        result["exact_mcnemar_two_sided_p"] = min(1.0, 2 * tail / 2**discordant)
        rng = np.random.default_rng(4281)
        ci = np.quantile(rng.choice(diff, (20000, len(diff))).mean(1), [.025, .975])
        result["paired_bootstrap_95_pp"] = (100 * ci).tolist()
    else:
        result["zero_discordance_exact_upper_95_pp"] = 100 * (1 - 0.05 ** (1 / len(diff)))
    return result


def score():
    design = read(RUN / "design.json")
    masks = design["masks"]
    arms = design.get("arms", ["native", *("raw-"+m for m in masks), *("tuned-"+m for m in masks)])
    readings = {}
    for p in BLIND.glob("*-input.jsonl"):
        expected = {r["id"] for r in jsonlines(p)}
        if not expected:
            continue
        reply = jsonlines(p.with_name(p.name.replace("-input.", "-output.")))
        if len(reply) != len(expected) or {r["id"] for r in reply} != expected:
            raise ValueError(f"Missing or duplicate reviews for {p}")
        readings.update({r["id"]: r for r in reply})
    gold = {int(k): Fraction(v) for k, v in read(RUN / "gold.json").items()}
    outcomes = {}
    for panel, arm, row, key in records():
        idx = row["id"]
        result = extract(row) or readings.get(key)
        if result is None:
            raise ValueError(f"Missing reading for {key}")
        reading = checked_reading({**result, "id": key}, row["text"])
        v = reading["answer"]
        assert (arm, idx) not in outcomes
        outcomes[arm, idx] = {"arm": arm, "qid": idx, "panel": panel, "response_id": key,
                              "answer": v, "gold": str(gold[idx]), "correct": v is not None and Fraction(v) == gold[idx],
                              "basis": reading["basis"], "eos": row["eos"], "tokens": row["tokens"]}
    summary = {}
    panels = {k: [r["id"] for r in v] for k, v in design["panels"].items()}
    panels["pooled"] = [*panels["primary"], *panels["replication"]]
    assert len(outcomes) == len(arms) * len(panels["pooled"])
    for panel, ids in panels.items():
        groups = {}
        for arm in arms:
            rows = [outcomes[arm, i] for i in ids]
            agree = 0
            for r in rows:
                native = outcomes["native", r["qid"]]["answer"]
                if r["answer"] is not None and native is not None and Fraction(r["answer"]) == Fraction(native):
                    agree += 1
            groups[arm] = {"n": len(ids), "correct": sum(r["correct"] for r in rows),
                           "numerical_agreement_native": agree, "capped": sum(not r["eos"] for r in rows),
                           "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
                           "extraction_basis": dict(Counter(r["basis"] for r in rows)),
                           "vs_native": paired(outcomes, ids, "native", arm)}
            if arm.startswith("tuned-") and arm.replace("tuned-", "raw-") in arms:
                groups[arm]["vs_same_raw"] = paired(outcomes, ids, arm.replace("tuned-", "raw-"), arm)
        summary[panel] = groups
    with (RUN / "answers.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(outcomes.values()))))
        w.writeheader()
        w.writerows(outcomes.values())
    latency = read((RUN.parent if RUN.name == "confirmation" else RUN) / "latency.json")
    times = {arm: median(t) for arm, t in latency["ms_per_token"].items()}
    summary["latency"] = {arm: {"median_ms": t, "speedup": times["native"] / t} for arm, t in times.items()}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for arm, r in summary["pooled"].items():
        print(arm, r["correct"], r["numerical_agreement_native"], r["vs_native"], r["capped"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", nargs="?", help="Prepare blind readings for a named batch; omit to score.")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm:
        RUN = RUN / "confirmation"
        BLIND = RUN / "readings"
    if args.batch:
        prepare(args.batch)
    else:
        score()
