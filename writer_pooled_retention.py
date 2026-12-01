"""Summarize the common frozen models on both disjoint 2048-token development panels."""

from fractions import Fraction

from writer_followup import read, save
from writer_followup_score import math_pair
from writer_kv23 import RUN


def wrong_number_matches(rows):
    ids = sorted(
        i for i, r in rows["W0"].items() if not r["correct"] and r["answer"] is not None
    )
    matches = {}
    for arm in ("W8", "target23"):
        matches[arm] = {
            i: {
                "correct": rows[arm][i]["answer"] is not None
                and Fraction(rows[arm][i]["answer"])
                == Fraction(rows["W0"][i]["answer"])
            }
            for i in ids
        }
    return {
        "paired_match_frequency": math_pair(matches["target23"], matches["W8"], ids),
        "w8_correct_to_joint_native_wrong": [
            i
            for i in ids
            if rows["W8"][i]["correct"] and matches["target23"][i]["correct"]
        ],
        "w8_native_wrong_to_joint_correct": [
            i
            for i in ids
            if matches["W8"][i]["correct"] and rows["target23"][i]["correct"]
        ],
    }


def run():
    arms = ("W0", "W8", "target23")
    combined = {a: {} for a in arms}
    wrong_matches = {}
    for split in ("retention-long", "coverage-dev"):
        rows = read(RUN / (split + "-scores.json"))["rows"]
        wrong_matches[split] = wrong_number_matches(rows)
        for arm in arms:
            assert len(rows[arm]) == 512 and combined[arm].keys().isdisjoint(rows[arm])
            combined[arm].update(rows[arm])
    ids = sorted(combined["W0"])
    assert all(set(combined[a]) == set(ids) for a in arms)
    groups = {
        "all": ids,
        "native_correct": [i for i in ids if combined["W0"][i]["correct"]],
        "native_incorrect": [i for i in ids if not combined["W0"][i]["correct"]],
    }
    summary = {
        k: {
            a + " vs " + b: math_pair(combined[a], combined[b], subset)
            for a, b in (("target23", "W8"), ("W8", "W0"), ("target23", "W0"))
        }
        for k, subset in groups.items()
    }
    save(
        RUN / "pooled-retention.json",
        {
            "scope": "Descriptive pooling of two disjoint 512-question draws from the same train split, at 2048 generated tokens, using only identical frozen arms. The second study followed inspection of the first.",
            "groups": summary,
            "matches_native_wrong_number": {
                **wrong_matches,
                "pooled": wrong_number_matches(combined),
            },
        },
    )


if __name__ == "__main__":
    run()
