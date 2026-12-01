"""Score the registered first-three-cycle experiment by final numeric answers."""

import json
from decimal import Decimal
from math import comb

from check_trained_decode import number, worked_final_number
from experiment import write_json
from front_three_data import RUN


def paired(reference, candidate):
    gain = [k for k in reference if candidate[k] and not reference[k]]
    loss = [k for k in reference if reference[k] and not candidate[k]]
    n = len(gain) + len(loss)
    probability = min(1.0, 2 * sum(comb(n, i) for i in range(min(len(gain), len(loss)) + 1)) / 2**n)
    return {"candidate_only": gain, "reference_only": loss, "two_sided_p": probability}


def main():
    study = json.loads((RUN / "study.json").read_text())
    qids = json.loads((RUN / "question-ids.json").read_text())
    short_ids = None
    reference_gold = {}
    answers, correct, results = {}, {}, {}
    for arm in ["full", "old-29", *study["arms"]]:
        records_by_format = {}
        for fmt, limit in (("worked", study["max_generated_tokens"]), ("answer-only", 48)):
            data = json.loads((RUN / f"{arm}-{fmt}.json").read_text())
            rows = data["records"]
            if data["max_new_tokens"] != limit or "MI250" not in data["execution"]["gpu"]:
                raise ValueError(f"{arm}: wrong device or generation limit")
            ids = [int(r["id"]) for r in rows]
            if fmt == "answer-only" and short_ids is None:
                short_ids = ids
            if ids != (qids if fmt == "worked" else short_ids):
                raise ValueError(f"{arm}: question IDs out of order")
            gold = {i: Decimal(r["gold"]) for i, r in zip(ids, rows, strict=True)}
            if fmt not in reference_gold:
                reference_gold[fmt] = gold
            if reference_gold[fmt] != gold:
                raise ValueError(f"{arm}: inconsistent gold")
            records_by_format[fmt] = [
                (i, next(iter(row["modes"].values())), gold[i]) for i, row in zip(ids, rows, strict=True)
            ]
        worked = records_by_format["worked"]
        answers[arm] = {i: worked_final_number(r["text"]) if r["eos"] else None for i, r, _ in worked}
        correct[arm] = {i: answers[arm][i] == gold for i, _, gold in worked}
        results[arm] = {
            "worked_correct": sum(correct[arm].values()),
            "worked_questions": len(worked),
            "worked_correct_within_384": sum(correct[arm][i] and r["steps"] <= 384 for i, r, _ in worked),
            "worked_reached_eos": sum(r["eos"] for _, r, _ in worked),
            "worked_parseable": sum(v is not None for v in answers[arm].values()),
            "same_numeric_answer_as_full": sum(
                v is not None and v == answers["full"][i] for i, v in answers[arm].items()
            ),
            "answer_only_correct": sum(
                r["eos"] and number(r["text"]) == gold for _, r, gold in records_by_format["answer-only"]
            ),
            "answer_only_questions": len(records_by_format["answer-only"]),
        }
    comparisons = [
        ("late6-gold", "late6-mixed"),
        ("late6-mixed", "front-sliding-mixed"),
        ("late6-mixed", "back-sliding-mixed"),
        ("front-sliding-mixed", "back-sliding-mixed"),
        ("front-sliding-mixed", "front-cycle-mixed"),
        ("front-cycle-mixed", "front-single-mixed"),
    ]
    report = {
        "counts": results,
        "pairs": {f"{c} vs {r}": paired(correct[r], correct[c]) for r, c in comparisons},
        "worked_out_of": len(qids),
        "answer_only_out_of": len(short_ids),
        "answer_agreement_denominator": "all 96 worked questions; either invalid or truncated counts as a disagreement",
    }
    write_json(RUN / "math-results.json", report)
    for arm, counts in results.items():
        print(arm, counts["worked_correct"], counts["answer_only_correct"], flush=True)


if __name__ == "__main__":
    main()
