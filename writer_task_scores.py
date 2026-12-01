"""Paired final numeric accuracy and competence retention on frozen W8/W0 correctness strata."""

from fractions import Fraction
from statistics import mean

import numpy as np

from answer_recovery import answer_key
from writer_followup import read, save
from writer_followup_score import math_pair
from writer_kv23 import RUN, W8
from writer_task_policy import ARMS, DESIGN, LEARNED, ROOT, sha


def samples(panel, partial):
    spec = read(DESIGN)
    digests = {}
    for arm in LEARNED:
        path = ROOT / (arm + "-train.json")
        if path.exists():
            trace = read(path)
            assert trace["train_sha256"] == spec["train_sha256"] and trace[
                "design_sha256"
            ] == sha(DESIGN)
            digests[arm] = trace["checkpoint_sha256"]
    for q in spec["panels"][panel]:
        for a in ARMS:
            folder = (
                RUN / "online-pulse"
                if panel == "previous" and a not in LEARNED
                else ROOT / panel
            )
            f = folder / a / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            row = read(f)
            assert (row["id"], row["arm"], row["depth"], row["site"]) == (
                q["id"],
                a,
                24,
                q["site"],
            )
            assert tuple(row["sources"]) == (() if a == "W0" else W8)
            if a in LEARNED:
                assert row["checkpoint_sha256"] == digests[a]
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in row["gpu"]
            assert 0 < row["steps"] <= 2048 and (row["eos"] or row["steps"] == 2048)
            yield q, row, answer_key(f"qwen-retention-train-{q['id']}", row["text"])


def summarize(
    panel,
    results,
    *,
    design=DESIGN,
    root=ROOT,
    arms=ARMS,
    reference="W8",
    primary=(("conditional", "uniform"), ("conditional", "shuffled")),
    contrasts=None,
):
    ids = [q["id"] for q in read(design)["panels"][panel]]
    assert set(results) == set(arms) and all(
        set(v) == set(ids) for v in results.values()
    )
    if contrasts is None:
        contrasts = [
            *primary,
            ("shuffled", "uniform"),
            *((a, "W8") for a in ("W0", *LEARNED)),
        ]
    pairs = {}
    for a, b in contrasts:
        x, y = results[a], results[b]
        p = math_pair(x, y, ids)
        if (a, b) in primary:
            delta = np.array(
                [int(x[i]["correct"]) - int(y[i]["correct"]) for i in ids],
                dtype=np.int8,
            )
            boot = (
                np.random.default_rng(27112833)
                .choice(delta, (40000, len(delta)))
                .mean(1)
            )
            p["two_primary_simultaneous95"] = np.quantile(
                boot, [0.0125, 0.9875]
            ).tolist()
        p["gained_ids"] = [i for i in ids if x[i]["correct"] and not y[i]["correct"]]
        p["lost_ids"] = [i for i in ids if y[i]["correct"] and not x[i]["correct"]]
        pairs[a + " vs " + b] = p
    strata = {}
    for w0 in (False, True):
        for w8 in (False, True):
            group = [
                i
                for i in ids
                if results["W0"][i]["correct"] == w0
                and results[reference][i]["correct"] == w8
            ]
            strata[f"W0={w0},{reference}={w8}"] = {
                "n": len(group),
                "correct": {
                    a: sum(rows[i]["correct"] for i in group)
                    for a, rows in results.items()
                },
                "primary_pairs": {
                    a + " vs " + b: math_pair(results[a], results[b], group)
                    for a, b in primary
                }
                if group
                else {},
            }

    def matches(x, y):
        return x is not None and y is not None and Fraction(x) == Fraction(y)

    save(
        root / (panel + "-scores.json"),
        {
            "panel": panel,
            "n": len(ids),
            "correct": {
                a: sum(r["correct"] for r in rows.values())
                for a, rows in results.items()
            },
            "pairs": pairs,
            "strata": strata,
            "truncated": {
                a: sum(not r["eos"] for r in rows.values())
                for a, rows in results.items()
            },
            "unresolved": {
                a: sum(r["answer"] is None for r in rows.values())
                for a, rows in results.items()
            },
            "mean_tokens": {
                a: mean(r["tokens"] for r in rows.values())
                for a, rows in results.items()
            },
            "answer_agreement": {
                a: {
                    b: sum(
                        matches(rows[i]["answer"], results[b][i]["answer"]) for i in ids
                    )
                    for b in ("W0", reference)
                }
                for a, rows in results.items()
            },
            "rows": results,
        },
    )
