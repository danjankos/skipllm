"""Paired final answers for folded Writer calibrations, using archived native and W8 controls."""

from fractions import Fraction
from statistics import mean

import numpy as np

from answer_recovery import answer_key
from writer_folded_ridge import ARMS, GROUPS, SPLIT, digest
from writer_followup import read, save
from writer_followup_score import math_pair
from writer_kv23 import RUN, W8
from writer_ridge_data import DESIGN


def samples(partial):
    design = RUN / "online-pulse-design.json"
    assert digest(design) == read(DESIGN)["dev_sha256"]
    shas = {}
    for cal in ("human", "rollout"):
        fit = RUN / SPLIT / (cal + "-fit.json")
        if fit.exists():
            shas[cal] = read(fit)["checkpoint_sha256"]
    for q in read(design)["panel"]:
        for arm in ARMS:
            folder = "online-pulse" if arm in ("W0", "W8") else SPLIT
            f = RUN / folder / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (r["id"], r["arm"], r["site"], r["depth"]) == (
                q["id"],
                arm,
                q["site"],
                24,
            )
            assert tuple(r["sources"]) == (() if arm == "W0" else W8)
            if folder == SPLIT:
                assert r["checkpoint_sha256"] == shas[arm.split("-")[0]]
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def summarize(results):
    ids = sorted(results["W8"])
    assert (
        len(ids) == 256
        and set(results) == set(ARMS)
        and all(set(v) == set(ids) for v in results.values())
    )
    correct = {
        arm: sum(r["correct"] for r in rows.values()) for arm, rows in results.items()
    }
    pairs = {}
    comps = [(a, "W8") for a in ARMS if a != "W8"] + [
        ("rollout-" + g, "human-" + g) for g in GROUPS
    ]
    primary = {("rollout-all", "W8"), ("human-all", "W8"), ("rollout-all", "human-all")}
    for a, b in comps:
        x, y = results[a], results[b]
        p = math_pair(x, y, ids)
        if (a, b) in primary:
            differences = np.array(
                [int(x[i]["correct"]) - int(y[i]["correct"]) for i in ids]
            )
            boot = (
                np.random.default_rng(27112805)
                .choice(differences, (40000, len(ids)))
                .mean(1)
            )
            p["three_primary_simultaneous95"] = np.quantile(
                boot, [0.025 / 3, 1 - 0.025 / 3]
            ).tolist()
        p["gained_ids"] = [i for i in ids if x[i]["correct"] and not y[i]["correct"]]
        p["lost_ids"] = [i for i in ids if y[i]["correct"] and not x[i]["correct"]]
        pairs[a + " vs " + b] = p

    def equiv(x, y):
        if x is None or y is None:
            return False
        return Fraction(x) == Fraction(y)

    agreement = {
        a: {
            b: sum(equiv(rows[i]["answer"], results[b][i]["answer"]) for i in ids)
            for b in ("W0", "W8")
        }
        for a, rows in results.items()
    }
    strata = {}
    for native in (False, True):
        for base in (False, True):
            take = [
                i
                for i in ids
                if results["W0"][i]["correct"] == native
                and results["W8"][i]["correct"] == base
            ]
            strata[f"W0={native},W8={base}"] = {
                "n": len(take),
                "correct": {
                    a: sum(rows[i]["correct"] for i in take)
                    for a, rows in results.items()
                },
            }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "n": len(ids),
            "correct": correct,
            "pairs": pairs,
            "answer_agreement": agreement,
            "old_answer_strata": strata,
            "truncated": {
                a: sum(not r["eos"] for r in rows.values())
                for a, rows in results.items()
            },
            "mean_tokens": {
                a: mean(r["tokens"] for r in rows.values())
                for a, rows in results.items()
            },
            "rows": results,
        },
    )
