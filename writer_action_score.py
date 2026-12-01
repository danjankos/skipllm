"""Blind numeric outcomes, native-token interventions and reproducible training subsets."""

import hashlib
import random
from collections import Counter
from fractions import Fraction

from answer_recovery import answer_key
from writer_action_study import (
    BASE,
    CASES,
    DESIGN,
    LEARNED,
    OLD,
    PILOT,
    PLAN,
    PREVIOUS_ROOT,
    ROOT,
)
from writer_followup import read
from writer_kv23 import W8
from writer_task_policy import freeze, sha


def samples(panel, partial=False):
    spec = read(DESIGN)
    if panel in ("forced", "dev-forced"):
        fork_file = CASES if panel == "forced" else ROOT / "dev-forks.json"
        for q in read(fork_file)["cases"]:
            f = ROOT / panel / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["checked_common_prefix"] == q["at"]
                and r["changed_greedy_steps"] == r["forced_steps"] == 1
            )
            assert (
                r["checkpoint_sha256"] == spec["warm_sha256"]
                and r["arm"] == "native-one"
            )
            yield checked(q, r)
        return
    for q in spec["panels"][panel]:
        for a in BASE if panel == "calibration" else (*BASE, *LEARNED):
            folder = (
                PREVIOUS_ROOT / "new"
                if panel == "prior" and a in BASE
                else ROOT / panel
            )
            f = folder / a / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            digest = (
                None
                if a == "W0"
                else spec["warm_sha256"]
                if a == "uniform"
                else read(ROOT / (a + "-train.json"))["checkpoint_sha256"]
            )
            assert (
                r["arm"] == a
                and tuple(r["sources"]) == (() if a == "W0" else W8)
                and r["checkpoint_sha256"] == digest
            )
            if panel != "prior" or a in BASE:
                v = r["span_token_ids"]
                assert (
                    len(v) == r["steps"] - int(r["eos"])
                    and hashlib.sha256(str(v).encode()).hexdigest()
                    == r["generated_ids_sha256"]
                )
            yield checked(q, r)


def checked(q, r):
    assert (r["depth"], r["site"], r["id"]) == (24, q["site"], q["id"])
    assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]] in r["gpu"]
    assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
    return q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def scores(panel, arms):
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    gold = read(
        PREVIOUS_ROOT / "new-gold.json"
        if panel == "prior"
        else ROOT
        / (
            ({"forced": "calibration", "dev-forced": "dev"}.get(panel, panel))
            + "-gold.json"
        )
    )
    blind = blind_readings()
    results = {a: {} for a in arms}
    for q, r, k in samples(panel, True):
        if r["arm"] not in results:
            continue
        v = blind.get(k) or extract(r)
        if v is None:
            return None
        g = gold[str(q["id"])]
        results[r["arm"]][q["id"]] = {
            "answer": v["answer"],
            "correct": v["answer"] is not None and Fraction(v["answer"]) == Fraction(g),
            "gold": g,
            "key": k,
            "evidence": v["evidence"],
            "tokens": r["steps"] - int(r["eos"]),
            "eos": r["eos"],
            "gpu": r["gpu"],
        }
    n = (
        len(read(CASES if panel == "forced" else ROOT / "dev-forks.json")["cases"])
        if panel in ("forced", "dev-forced")
        else len(read(DESIGN)["panels"][panel])
    )
    return results if all(len(d) == n for d in results.values()) else None


def build_cases(panel):
    res = scores(panel, BASE)
    if res is None:
        return False
    items = []
    same = Counter()
    for q in read(DESIGN)["panels"][panel]:
        i = q["id"]
        native, warm = (res[a][i]["correct"] for a in BASE)
        if native == warm:
            same["both_correct" if warm else "both_wrong"] += 1
            continue
        native_r, warm_r = (read(ROOT / panel / a / f"{i}.json") for a in BASE)
        x, y = warm_r["span_token_ids"], native_r["span_token_ids"]
        at = next(
            (j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
        )
        assert at < len(x) or at < len(y)
        items.append(
            {
                **q,
                "group": "preserve" if warm else "recover",
                "shared": x[:at],
                "at": at,
                "w8_next": x[at] if at < len(x) else None,
                "native_tokens": y[at : at + 1],
                "native_ended": at == len(y),
                "warm_sha256": warm_r["generated_ids_sha256"],
                "w0_sha256": native_r["generated_ids_sha256"],
            }
        )
    freeze(
        ROOT / (panel + "-forks.json"),
        {
            "design_sha256": sha(DESIGN),
            "cases": items,
            "same": dict(same),
            "base_scores": res,
        },
    )
    return True


def make_plan():
    forced = scores("forced", ("native-one",))
    if forced is None:
        return False
    cfg = read(DESIGN)
    pilot = read(PILOT)
    old = read(PREVIOUS_ROOT / "warm-training-errors.json")
    rows = []
    excluded = []
    for pool, items in (("pilot", old["cases"]), ("expansion", read(CASES)["cases"])):
        for q in items:
            i = q["id"]
            warm = q["group"] == "preserve"
            if pool == "pilot":
                x, y = q["warm_next"], q["native_next"]
                changed = pilot["rows"][str(i)]["changed"]
            else:
                x = q["w8_next"]
                y = next(iter(q["native_tokens"]), None)
                changed = forced["native-one"][i]["correct"] != warm
            if x is None or y is None:
                excluded.append(
                    {"id": i, "pool": pool, "group": q["group"], "changed": changed}
                )
                continue
            rows.append(
                {
                    "id": i,
                    "pool": pool,
                    "group": q["group"],
                    "prefix": q["ids"] + q["shared"],
                    "at": q["at"],
                    "warm": x,
                    "native": y,
                    "target": x if warm else y,
                    "verified": changed,
                }
            )
    rng = random.Random(cfg["match_seed"])
    selections = {a: [] for a in LEARNED}
    cells = {}
    for pool in ("pilot", "expansion"):
        for group in ("recover", "preserve"):
            cell = [r for r in rows if r["group"] == group and r["pool"] == pool]
            positives = [r["id"] for r in cell if r["verified"]]
            random_ids = rng.sample([r["id"] for r in cell], len(positives))
            selections["verified"].extend(positives)
            selections["observed"].extend(random_ids)
            cells[pool + "_" + group] = {
                "eligible": len(cell),
                "verified": len(positives),
                "overlap": len(set(positives) & set(random_ids)),
            }
    orig = read(OLD / "train.json")
    other = {}
    for kind in ("text", "math"):
        other[kind] = [
            i
            for i, r in enumerate(orig)
            if (
                r["kind"] == "c4"
                if kind == "text"
                else r["kind"] != "c4"
                and old["rows"][str(r["id"])]["warm_correct"]
                and old["rows"][str(r["id"])]["w0_correct"]
            )
        ]
    order = random.Random(cfg["order_seed"])
    epochs = []
    for _ in range(cfg["epochs"]):
        batch = [["fork", j] for j in range(len(rows))]
        for name, values in other.items():
            batch.extend([name, j] for j in order.sample(values, len(rows)))
        order.shuffle(batch)
        epochs.append(batch)
    assert len({r["id"] for r in rows}) == len(rows)
    assert len(selections["verified"]) == len(selections["observed"])
    freeze(
        PLAN,
        {
            "design_sha256": sha(DESIGN),
            "forks_sha256": sha(CASES),
            "pilot_sha256": sha(PILOT),
            "rows": rows,
            "selected": selections,
            "epochs": epochs,
            "cells": cells,
            "terminal_excluded": excluded,
            "interventions": forced["native-one"],
        },
    )
    return True


def evaluate(panel):
    from writer_task_scores import summarize

    arms = (*BASE, *LEARNED)
    result = scores(panel, arms)
    if result is None:
        return False
    summarize(
        panel,
        result,
        design=DESIGN,
        root=ROOT,
        arms=arms,
        reference="uniform",
        primary=(("verified", "uniform"), ("verified", "observed")),
        contrasts=[
            ("verified", "uniform"),
            ("verified", "observed"),
            ("observed", "uniform"),
            *((a, "W0") for a in ("uniform", *LEARNED)),
        ],
    )
    return True
