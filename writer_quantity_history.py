"""Compare the original and uniformly distilled W8 writers on the same locked tasks."""

import argparse
import itertools
from collections import Counter
from fractions import Fraction

from answer_recovery import answer_key
from writer_action_study import OLD
from writer_followup import read, save
from writer_kv23 import RUN, W8
from writer_protection_seeds import generate_arm
from writer_target_quantity import DESIGN as PROBE
from writer_target_quantity import PREVIOUS
from writer_target_quantity import ROOT as MAIN
from writer_task_policy import freeze, sha

ROOT = MAIN / "writer-history"
DESIGN = ROOT / "design.json"
ARMS = ("W8", "uniform")
PANELS = ("contrast", "math")


def questions(panel):
    if panel == "contrast":
        return read(PROBE)["rows"]
    return read(PREVIOUS / "design.json")["panels"]["eval"]


def prepare():
    uniform = read(OLD / "uniform-train.json")
    from writer_label_replication import weights

    parent, name = weights("verified")
    warm = read(parent / (name + "-train.json"))
    assert (
        warm["warm_sha256"]
        == uniform["checkpoint_sha256"]
        == sha(OLD / "uniform.safetensors")
    )
    freeze(
        DESIGN,
        {
            "contrast_sha256": sha(PROBE),
            "math_sha256": sha(PREVIOUS / "design.json"),
            "historical_scores": sha(PREVIOUS / "eval-scores.json"),
            "uniform": uniform["checkpoint_sha256"],
            "verified": warm["checkpoint_sha256"],
            "protocol": "Secondary historical controls, declared before scoring the new quantity probe. Full depth raw W8 and uniform distilled W8 evaluated on all 108 quantity prompts and the same 512 prior development questions, same GPU type per question. Tabulate against native and verified final numeric responses, gains/losses over these successive stages, and trace the 3 known regressions. No retraining or official test.",
        },
    )


def worker(site, slot):
    for a in ARMS if slot % 2 == 0 else ARMS[::-1]:
        generate_arm(
            site,
            a,
            PANELS if slot % 4 < 2 else PANELS[::-1],
            ROOT,
            sha(DESIGN),
            None if a == "W8" else (OLD, "uniform"),
            get_questions=questions,
        )


def samples(partial=False):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    for p in PANELS:
        for q in questions(p):
            for a in ARMS:
                f = ROOT / "raw" / p / a / (str(q["id"]) + ".json")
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
                    r["design_sha256"],
                    r["checkpoint_sha256"],
                ) == (
                    q["id"],
                    a,
                    q["site"],
                    p,
                    24,
                    W8,
                    tag,
                    None if a == "W8" else cfg["uniform"],
                )
                assert (
                    {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                    in r["gpu"]
                    and 0 < r["steps"] <= 2048
                    and (r["eos"] or r["steps"] == 2048)
                )
                qid = ("qwen-retention-train-" if p == "math" else "tqcontrast-") + str(
                    q["id"]
                )
                yield q, r, answer_key(qid, r["text"])


def score():
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings
    from writer_label_score import final_clock
    from writer_protection_score import verified_packets
    from writer_target_quantity_score import category, measure

    cfg = read(DESIGN)
    assert (
        cfg["contrast_sha256"] == sha(PROBE)
        and cfg["math_sha256"] == sha(PREVIOUS / "design.json")
        and cfg["historical_scores"] == sha(PREVIOUS / "eval-scores.json")
    )
    assert (
        sha(OLD / "uniform.safetensors") == cfg["uniform"]
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    if len(list((ROOT / "raw").glob("*/*/*.json"))) != 1240:
        return False
    facts = read(PROBE)["transactions"]
    gold = read(PREVIOUS / "eval-gold.json")
    before = read(PREVIOUS / "eval-scores.json")["rows"]
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    blind = blind_readings()
    for q, r, key in samples():
        val = blind.get(key) or extract(r)
        if val is None:
            return False
        p = r["panel"]
        i = str(q["id"])
        n = val["answer"]
        item = {"key": key, "answer": n, "evidence": val["evidence"], "eos": r["eos"]}
        if p == "math":
            item["answer"] = final_clock(q["question"], r["text"]) or n
            item["correct"] = item["answer"] is not None and Fraction(
                item["answer"]
            ) == Fraction(gold[i])
        else:
            item["category"] = category(facts[q["transaction"]], n)
        rows[p][r["arm"]][i] = item
    main = read(MAIN / "scores.json")
    path = ("W0", "W8", "uniform", "verified")
    all_math = {"W0": before["W0"], "verified": before["verified"], **rows["math"]}
    all_contrast = {"W0": main["W0"], "verified": main["verified"], **rows["contrast"]}
    metrics, anchors = measure(facts, all_contrast)
    contrast = {a: {**metrics[a], "anchor": anchors[a]} for a in path}
    correctness_paths = Counter(
        "".join(str(int(all_math[a][i]["correct"])) for a in path) for i in gold
    )
    assert all(
        set(all_math[a]) == set(gold) and len(all_contrast[a]) == 108 for a in path
    )
    cases = read(PREVIOUS / "report.json")["warm_only_correct_runs_out_of_nine"]
    regressions = [i for i, x in cases.items() if x["old"] == x["new"] == 0]
    packets, keys = verified_packets("tqhistory*-input.jsonl")
    assert keys.issubset(
        {v["key"] for arms in rows.values() for d in arms.values() for v in d.values()}
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "main_scores_sha256": sha(MAIN / "scores.json"),
            "correct": {
                a: sum(x["correct"] for x in d.values()) for a, d in all_math.items()
            },
            "path_order": list(path),
            "correctness_paths": dict(sorted(correctness_paths.items())),
            "transitions": {
                a + " to " + b: math_pair(all_math[b], all_math[a])
                for a, b in itertools.pairwise(path)
            },
            "warm_only_correct": {
                a: sum(all_math[a][i]["correct"] for i in cases) for a in path
            },
            "three_regressions": {
                i: {a: all_math[a][i]["answer"] for a in path} for i in regressions
            },
            "contrast": contrast,
            "generations": 1240,
            "additional_blind_packets": packets,
            "additional_blind_answers": len(keys),
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570", "score"))
    p.add_argument("slot", nargs="?", type=int, default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "score":
        if not score():
            raise SystemExit("Waiting for generation or blind readings")
    else:
        worker(a.action, a.slot)
