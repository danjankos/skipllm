"""Compare length-group retention after balancing annotated reference calculation counts."""

from collections import Counter
from pathlib import Path

import numpy as np

from depth_study import read_rows
from writer_followup import read, save
from writer_kv23 import RUN


def compare(rows, left, right, lengths, counts):
    groups = []
    for lower, upper in ((0, 2), (3, 3), (4, 1000)):
        group = []
        for short in (True, False):
            ids = [
                i
                for i in rows[left]
                if lower <= counts[i] <= upper and (lengths[i] <= 192) == short
            ]
            changes = np.array(
                [
                    int(rows[left][i]["correct"]) - int(rows[right][i]["correct"])
                    for i in ids
                ]
            )
            group.append(changes)
        groups.append(group)
    if any(not len(v) for g in groups for v in g):
        raise ValueError("Each reference-step stratum must contain both length groups")
    weights = np.array([len(x) * len(y) / (len(x) + len(y)) for x, y in groups])
    weights /= weights.sum()
    rng = np.random.default_rng(27112754)
    replicates = np.zeros(20000)
    detail = []
    for group, weight in zip(groups, weights):
        short, long = group
        replicates += weight * (
            rng.choice(short, (20000, len(short))).mean(1)
            - rng.choice(long, (20000, len(long))).mean(1)
        )
        detail.append(
            {
                "short_n": len(short),
                "long_n": len(long),
                "short_wins": int((short == 1).sum()),
                "short_losses": int((short == -1).sum()),
                "long_wins": int((long == 1).sum()),
                "long_losses": int((long == -1).sum()),
                "weight": weight,
                "short_minus_long": float(short.mean() - long.mean()),
            }
        )
    return {
        "by_calculation_count": dict(zip(("0-2", "3", "4+"), detail)),
        "standardized_short_minus_long": sum(
            g["weight"] * g["short_minus_long"] for g in detail
        ),
        "stratified_bootstrap95": np.quantile(replicates, [0.025, 0.975]).tolist(),
    }


def run():
    path = Path(
        read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"]["path"]
    )
    records = read_rows(path)
    answer = {str(i): r["answer"] for i, r in enumerate(records)}
    report = {
        "definition": "Count annotated <<...>> calculations in the GSM8K human reference. Compare <=192 vs longer prompt+reference within 0-2, 3, and 4+ calculation bins. Average paired correctness differences using weights proportional to n_short*n_long/(n_short+n_long). Exploratory; potentially confounded within bins.",
        "panels": {},
    }
    for split, length_file in (
        ("retention-long", "training-length-coverage.json"),
        ("coverage-dev", "coverage-lengths.json"),
    ):
        scores = RUN / (split + "-scores.json")
        if not scores.is_file():
            continue
        rows = read(scores)["rows"]
        lengths = read(RUN / length_file)
        if split == "retention-long":
            lengths = lengths["lengths"]
        counts = {i: answer[i].count("<<") for i in rows["W8"]}
        assert counts.keys() == lengths.keys() and all(
            v == answer[i].count(">>") for i, v in counts.items()
        )
        pairs = [("target23", "W8")]
        if split == "coverage-dev":
            pairs.append(("spread-targets", "early-targets"))
        report["panels"][split] = {
            "calculation_histogram": dict(Counter(counts.values())),
            "comparisons": {
                a + " vs " + b: compare(rows, a, b, lengths, counts) for a, b in pairs
            },
        }
    save(RUN / "reference-step-retention.json", report)


if __name__ == "__main__":
    run()
