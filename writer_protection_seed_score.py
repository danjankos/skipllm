"""Question-paired final-answer comparisons for two new training orders."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from answer_recovery import answer_key
from writer_followup import read, save
from writer_followup_score import extract, math_pair
from writer_kv23 import W8
from writer_kv23_score import blind_readings
from writer_protection_score import verified_packets
from writer_protection_seeds import (
    BASES,
    DESIGN,
    ORDERS,
    ORIGINAL,
    ORIGINAL_DESIGN,
    ORIGINAL_PLAN,
    PANELS,
    RERUNS,
    ROOT,
    SCOPES,
    SVAMP,
    checkpoint,
    questions,
    scopes,
)
from writer_task_policy import freeze, sha

ANALYSIS = ROOT / "analysis.json"


def freeze_analysis():
    freeze(
        ANALYSIS,
        {
            "design_sha256": sha(DESIGN),
            "numeric_consensus": "Secondary diagnosis. For the same supervision method, take three free answers (original order, A, B). Return the numeric answer with at least two votes, otherwise retain the original order's answer including null. Fractions normalized exactly; null is never a vote. Count altered outputs, rescues and losses relative to original; this uses three decodes, not a single-model performance claim.",
            "paired_seed_signs": "For each question, count how often the new protected arm alone is correct and how often the new matched arm alone is correct, cross-tabulated for orders A and B. For native agreement require both answers numeric.",
        },
    )


def samples(panel, partial=False):
    cfg = read(DESIGN)
    expected = {"W0": None, "verified": cfg["warm_sha256"], **cfg["original_models"]}
    for a in RERUNS:
        folder, arm = checkpoint(a)
        f = folder / (arm + "-train.json")
        if f.exists():
            expected[a] = read(f)["checkpoint_sha256"]
    dg = sha(DESIGN)
    for q in questions(panel):
        i = q["id"]
        source = "svamp" if panel == "svamp396" else "qwen-retention-train"
        for a in scopes(panel):
            f = ROOT / "raw" / panel / a / (str(i) + ".json")
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["id"],
                r["arm"],
                r["site"],
                r["panel"],
                r["depth"],
                tuple(r["sources"]),
            ) == (i, a, q["site"], panel, 24, () if a == "W0" else W8)
            assert r["checkpoint_sha256"] == expected[a] and r["design_sha256"] == dg
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield q, r, answer_key(f"{source}-{i}", r["text"])


def numeric(v):
    return None if v is None else Fraction(v)


def panel_gold(panel):
    from writer_protection import OP

    return read(
        {
            "repeat768": ORIGINAL / "new-gold.json",
            "previous384": OP / "fresh-gold.json",
            "fresh512": ROOT / "fresh-gold.json",
            "svamp396": SVAMP.parent / "gold.json",
        }[panel]
    )


def averaged_interval(rows, ids, panel, *, order_pairs=None, bounds=None):
    # Taking the mean within question before resampling keeps the two seeds paired.
    if order_pairs is None:
        order_pairs = [("protected-" + s, "matched-" + s) for s in ORDERS]
    p = np.array(
        [
            [
                int(rows[left][i]["correct"]) - int(rows[right][i]["correct"])
                for i in ids
            ]
            for left, right in order_pairs
        ]
    )
    delta = p.mean(axis=0)
    signs = Counter(tuple(x) for x in p.T.tolist())
    if panel == "svamp396":
        by_id = dict(zip(ids, delta, strict=True))
        delta = np.array(
            [np.mean([by_id[i] for i in f["items"]]) for f in read(SVAMP)["families"]]
        )
    rng = np.random.default_rng(27112914)
    means = np.concatenate(
        [rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(80)]
    )
    if bounds is None:
        bounds = (
            [0.0125, 0.9875] if panel in ("repeat768", "fresh512") else [0.025, 0.975]
        )
    return {
        "delta": float(delta.mean()),
        "interval": np.quantile(means, bounds).tolist(),
        "levels": bounds,
        "unit": "family" if panel == "svamp396" else "question",
        "questions": len(ids),
        "units": len(delta),
        "sign_pairs_a_b": {f"{a},{b}": v for (a, b), v in sorted(signs.items())},
    }


def consensus(models, ids, gold):
    answers = {}
    for i in ids:
        values = [numeric(model[i]["answer"]) for model in models]
        counts = Counter(x for x in values if x is not None)
        winner = counts.most_common(1)
        v = winner[0][0] if winner and winner[0][1] >= 2 else values[0]
        answers[i] = {
            "correct": v is not None and v == numeric(gold[i]),
            "answer": None if v is None else str(v),
        }
    return {
        "correct": sum(x["correct"] for x in answers.values()),
        "changed_numeric": sum(
            numeric(answers[i]["answer"]) != numeric(models[0][i]["answer"])
            for i in ids
        ),
        "vs_original_order": math_pair(answers, models[0], ids),
    }


def order_stability(rows, scope):
    """Count whether the same warm ability survives or is recovered at all three orders."""
    results = {"warm_correct": [0] * 4, "warm_wrong": [0] * 4}
    unanimous_numeric = 0
    models = [rows[scope], *(rows[scope + "-" + seed] for seed in ORDERS)]
    for i, warm in rows["verified"].items():
        right = sum(arm[i]["correct"] for arm in models)
        results["warm_correct" if warm["correct"] else "warm_wrong"][right] += 1
        answers = [numeric(arm[i]["answer"]) for arm in models]
        unanimous_numeric += answers[0] is not None and len(set(answers)) == 1
    return {
        "correct_in_0_1_2_3_orders": results,
        "unanimous_numeric": unanimous_numeric,
    }


def compare_stable_answers(rows):
    all_right = {
        a: {
            i: {
                "correct": all(
                    rows[a + suffix][i]["correct"] for suffix in ("", "-a", "-b")
                )
            }
            for i in rows["verified"]
        }
        for a in SCOPES
    }
    return {
        label: math_pair(
            all_right["protected"],
            all_right["matched"],
            [i for i, v in rows["verified"].items() if v["correct"] == right],
        )
        for label, right in (("warm_correct", True), ("warm_wrong", False))
    }


def score(panel):
    gold = panel_gold(panel)
    ids = [str(q["id"]) for q in questions(panel)]
    assert len(ids) == len(set(ids)) and set(ids) <= gold.keys()
    if any(
        not (ROOT / "raw" / panel / a / (i + ".json")).exists()
        for i in ids
        for a in scopes(panel)
    ):
        return False
    blind = blind_readings()
    rows = {a: {} for a in scopes(panel)}
    for q, r, k in samples(panel):
        i = str(q["id"])
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        val = numeric(v["answer"])
        rows[r["arm"]][i] = {
            "key": k,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "correct": val is not None and val == numeric(gold[i]),
            "eos": r["eos"],
        }
    if panel != "fresh512":
        prev = read(
            {
                "repeat768": ORIGINAL / "new-scores.json",
                "previous384": ORIGINAL / "previous-scores.json",
                "svamp396": SVAMP.parent / "scores.json",
            }[panel]
        )
        rows.update({a: prev["rows"][a] for a in BASES})
    assert all(set(d) == set(ids) for d in rows.values())
    keep = [i for i in ids if rows["verified"][i]["correct"]]
    recover = [i for i in ids if not rows["verified"][i]["correct"]]
    comparisons = {}
    for suffix in ("", "-a", "-b"):
        a, b = ("protected" + suffix, "matched" + suffix)
        comparisons[a + " vs " + b] = math_pair(rows[a], rows[b], ids)
        for arm in (a, b):
            comparisons[arm + " vs verified"] = math_pair(
                rows[arm], rows["verified"], ids
            )

    def correct(a, sub):
        return sum(rows[a][i]["correct"] for i in sub)

    pairs = read(SVAMP)["families"] if panel == "svamp396" else []
    archived_models = {
        a: [rows[a], *[rows[a + "-" + s] for s in ORDERS]] for a in SCOPES
    }
    save(
        ROOT / (panel + "-scores.json"),
        {
            "design_sha256": sha(DESIGN),
            "analysis_sha256": sha(ANALYSIS),
            "n": len(ids),
            "correct": {a: correct(a, ids) for a in rows},
            "initially_correct": len(keep),
            "initially_wrong": len(recover),
            "retained": {a: correct(a, keep) for a in rows},
            "recovered": {a: correct(a, recover) for a in rows},
            "numeric_agreement_native": {
                a: sum(
                    x["answer"] is not None
                    and numeric(x["answer"]) == numeric(rows["W0"][i]["answer"])
                    for i, x in d.items()
                )
                for a, d in rows.items()
            },
            "unresolved": {
                a: sum(x["answer"] is None for x in d.values()) for a, d in rows.items()
            },
            "truncated": {
                a: sum(not x["eos"] for x in d.values()) for a, d in rows.items()
            },
            "both_correct": {
                a: sum(all(d[i]["correct"] for i in f["items"]) for f in pairs)
                for a, d in rows.items()
            }
            if pairs
            else {},
            "averaged_new_orders": averaged_interval(rows, ids, panel),
            "pairs": comparisons,
            "consensus": {
                a: consensus(models, ids, gold) for a, models in archived_models.items()
            },
            "rows": rows,
        },
    )
    return True


def audit():
    from depth_study import read_rows
    from writer_protection_score import raw as prior_raw

    cfg = read(DESIGN)
    prior = read(ORIGINAL_PLAN)
    assert (
        sha(ORIGINAL_PLAN) == cfg["original_plan"]
        and sha(ORIGINAL_DESIGN) == cfg["original_design"]
    )
    assert (
        sha(SVAMP) == cfg["svamp_design"]
        and sha(ORIGINAL / "combined-report.json") == cfg["original_report"]
    )
    assert read(ANALYSIS)["design_sha256"] == sha(DESIGN)
    results = {p: read(ROOT / (p + "-scores.json")) for p in PANELS}
    train_file = Path(
        read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"]["path"]
    )
    train_questions = read_rows(train_file)
    svamp = {r["ID"]: r for r in read(SVAMP.parent / "source/SVAMP.json")}
    seen_gsm = set()
    for p, d in results.items():
        assert d["design_sha256"] == sha(DESIGN) and d["analysis_sha256"] == sha(
            ANALYSIS
        )
        assert d["n"] == len(questions(p)) and all(
            len(x) == d["n"] for x in d["rows"].values()
        )
        gold = panel_gold(p)
        for q in questions(p):
            i = str(q["id"])
            if p == "svamp396":
                source = svamp[i]
                assert (
                    q["question"]
                    == source["Body"].strip() + " " + source["Question"].strip()
                )
                source_answer = str(source["Answer"])
            else:
                assert i not in seen_gsm
                seen_gsm.add(i)
                source = train_questions[q["id"]]
                assert q["question"] == source["question"].strip()
                source_answer = (
                    source["answer"].rsplit("####", 1)[1].strip().replace(",", "")
                )
            assert numeric(gold[i]) == numeric(source_answer)
            for a, rows in d["rows"].items():
                row = rows[i]
                assert row["correct"] == (numeric(row["answer"]) == numeric(gold[i]))
                if a in BASES and p != "fresh512":
                    file = (
                        SVAMP.parent / "raw" / a / (i + ".json")
                        if p == "svamp396"
                        else prior_raw(
                            "new" if p == "repeat768" else "previous", a, q["id"]
                        )
                    )
                    old = read(file)
                    prefix = "svamp" if p == "svamp396" else "qwen-retention-train"
                    assert row["key"] == answer_key(f"{prefix}-{i}", old["text"])
                    assert (
                        old["id"] == q["id"]
                        and old["site"] == q["site"]
                        and row["eos"] == old["eos"]
                    )
    training = {}
    seen = []
    for s in ORDERS:
        path = ROOT / s / "plan.json"
        plan = read(path)
        assert plan["rows"] == prior["rows"] and plan["design_sha256"] == sha(DESIGN)
        assert all(
            sorted(a) == sorted(b) and a != b
            for a, b in zip(plan["epochs"], prior["epochs"], strict=True)
        )
        seen.append(plan["epochs"])
        for a in SCOPES:
            f = ROOT / s
            t = read(f / (a + "-train.json"))
            txt = read(f / (a + "-text.json"))
            assert t["counts"] == {
                "kl_positions": 21120,
                "math_ce_positions": 164,
                "input_tokens": 160934,
            }
            assert (
                t["steps"] == 660
                and sum(t["scope"].values()) == 19005440
                and t["plan_sha256"] == sha(path)
            )
            assert (
                t["warm_sha256"] == cfg["warm_sha256"]
                and t["initial_logits_exact"]
                and t["installed_final_logits_exact"]
            )
            assert (
                t["design_sha256"] == sha(DESIGN)
                and sha(f / (a + ".safetensors"))
                == txt["checkpoint_sha256"]
                == t["checkpoint_sha256"]
            )
            assert (
                txt["audit"]["cost_equal_to_w8"]
                and txt["audit"]["restored_own_logits_exact"]
            )
            training[a + "-" + s] = {
                "digest": t["checkpoint_sha256"],
                "gpu_seconds": t["gpu_seconds"],
                "text": txt["summary"],
            }
    assert all(a != b for a, b in zip(*seen, strict=True))
    assert len({x["digest"] for x in training.values()}) == 4
    n_packets, keys = verified_packets("ordr*-input.jsonl")
    count = sum(len(list((ROOT / "raw" / p).glob("*/*.json"))) for p in PANELS)
    assert count == sum(len(scopes(p)) * len(questions(p)) for p in PANELS) == 10288
    assert read(ORIGINAL.parents[2] / "component-gate.json")["open_test"] is False
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "analysis_sha256": sha(ANALYSIS),
            "scores_sha256": {p: sha(ROOT / (p + "-scores.json")) for p in PANELS},
            "training": training,
            "correct": {p: d["correct"] for p, d in results.items()},
            "averaged_new_orders": {
                p: d["averaged_new_orders"] for p, d in results.items()
            },
            "consensus": {p: d["consensus"] for p, d in results.items()},
            "stability": {
                p: {a: order_stability(d["rows"], a) for a in SCOPES}
                for p, d in results.items()
            },
            "paired_three_order_correctness": {
                p: compare_stable_answers(d["rows"])
                for p, d in results.items()
                if p != "svamp396"
            },
            "new_generations": count,
            "blind_readings": len(keys),
            "blind_packets": n_packets,
            "official_gate_open": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "audit", *PANELS))
    a = p.parse_args().action
    if a == "prepare":
        freeze_analysis()
    elif a == "audit":
        audit()
    elif not score(a):
        p.exit(1, "Waiting for generations or blind readings.\n")
