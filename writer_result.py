"""Paired passage-level estimates for the writer placement and alignment experiments."""

import json
from pathlib import Path

import numpy as np

from experiment import write_json
from writer_placement import LOSS_ARMS, RUN


def read(p):
    return json.loads(p.read_text())


def paired(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right] or [
        r["n"] for r in left
    ] != [r["n"] for r in right]:
        raise ValueError("Unpaired evaluation rows")
    counts = np.array([r["n"] for r in left])
    indices = np.random.default_rng(271129).integers(len(left), size=(10000, len(left)))
    results = {}
    for k in ("match", "nll", "kl"):
        delta = np.array([a[k] - b[k] for a, b in zip(left, right, strict=True)])
        samples = delta[indices].sum(1) / counts[indices].sum(1)
        results[k] = {
            "difference": float(delta.sum() / counts.sum()),
            "paired_passage_bootstrap_95": np.quantile(
                samples, [0.025, 0.975]
            ).tolist(),
        }
    return results


def main():
    e7 = read(RUN / "e7.json")
    e8 = {arm: read(RUN / arm / "evaluation.json") for arm in ["unaligned", *LOSS_ARMS]}
    train = {arm: read(RUN / arm / "training.json") for arm in LOSS_ARMS}
    budget = read(RUN / "study.json")["e8"]
    assert all(
        x["steps"] == budget["steps"]
        and x["tokens"] == budget["tokens"]
        and x["initial_logits_exact"]
        for x in train.values()
    )
    assert len({x["trainable_parameters"] for x in train.values()}) == 1
    old = read(Path("results/writer-trial/writer-layouts.json"))["raw_totals"]
    for arm, prev in [("W0", "native"), ("W1", "compact-24"), ("W2", "spread-24")]:
        assert sum(r["match"] for r in e7[arm]["rows"][:32]) == old[prev]["match"]
    for x, y in zip(e7["W2"]["rows"], e8["unaligned"]["rows"], strict=True):
        assert (x["id"], x["n"], x["match"]) == (y["id"], y["n"], y["match"]) and abs(
            x["nll"] - y["nll"]
        ) < 1e-5
    all_arms = {**e7, **e8}
    pairs = {}
    for a, b in [
        ("W2", "W1"),
        ("W3", "W2"),
        ("W3", "W5"),
        ("W4", "W2"),
        ("W5", "W2"),
        ("W6", "W2"),
        ("kl", "W2"),
        ("aligned", "kl"),
        ("read", "kl"),
        ("kv-hidden", "kl"),
        ("aligned", "kv-hidden"),
    ]:
        pairs[f"{a} vs {b}"] = {
            "fresh": paired(all_arms[a]["rows"][32:], all_arms[b]["rows"][32:]),
            "cached": paired(all_arms[a]["cached_rows"], all_arms[b]["cached_rows"]),
        }
    write_json(
        RUN / "report.json",
        {
            "historical_counts_reproduced": True,
            "unaligned_matches_W2": True,
            "training": train,
            "comparisons": pairs,
            "e7": {
                a: {k: v for k, v in val.items() if k not in ("rows", "cached_rows")}
                for a, val in e7.items()
            },
            "e8": {
                a: {k: v for k, v in val.items() if k not in ("rows", "cached_rows")}
                for a, val in e8.items()
            },
            "math": read(RUN / "math-results.json")["summary"],
            **(
                {
                    "same_question_hardware_replay": read(
                        RUN / "math-replay-results.json"
                    )["summary"]
                }
                if (RUN / "math-replay-results.json").exists()
                else {}
            ),
        },
    )


if __name__ == "__main__":
    main()
