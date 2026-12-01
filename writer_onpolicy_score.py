"""Score all-question arithmetic/word interventions and fit one outcome gate on acquisition only."""

import argparse
import math
from fractions import Fraction

from answer_recovery import answer_key
from writer_followup import read, save
from writer_followup_score import extract, math_pair
from writer_kv23_score import blind_readings
from writer_onpolicy import DESIGN, KINDS, PARENT, ROOT, basefile, checked_base
from writer_task_policy import freeze, sha

GATE = ROOT / "gate.json"
ARMS = ("W0", "verified", *KINDS)
GPUS = {"local": "4090", "diamond": "MI250", "x570": "9700"}


def samples(panel, partial=False, *, root=ROOT, design=DESIGN):
    cfg = read(design)
    digest = sha(design)
    for q in cfg["panels"][panel]:
        i = q["id"]
        for a in ARMS:
            if a in KINDS:
                sel = root / panel / "selection" / f"{i}.json"
                if not sel.exists() and partial:
                    continue
                selection = read(sel)
                assert (
                    selection["site"],
                    selection["id"],
                    selection["design_sha256"],
                ) == (q["site"], i, digest)
                point = selection["items"][a]
                if point is None:
                    continue
                f = root / panel / a / f"{i}.json"
                if not f.exists() and partial:
                    continue
                r = read(f)
                assert (
                    r["point"] == point
                    and r["design_sha256"] == digest
                    and r["checkpoint_sha256"] == cfg["weights"]
                )
                assert (
                    0 <= selection["first"] < point["at"] == r["checked_common_prefix"]
                )
                assert r["changed_greedy_steps"] == r["forced_steps"] == 1
                assert all(
                    math.isfinite(m) and m >= 0
                    for m in (point["teacher_margin"], r["student_margin"])
                )
            else:
                if partial and not basefile(panel, a, i, root).exists():
                    continue
                r = checked_base(panel, a, q, cfg, root)
            assert (r["arm"], r["depth"], r["id"], r["site"]) == (a, 24, i, q["site"])
            assert (
                GPUS[q["site"]] in r["gpu"]
                and 0 < r["steps"] <= 2048
                and (r["eos"] or r["steps"] == 2048)
            )
            yield q, r, answer_key(f"qwen-retention-train-{i}", r["text"])


def act(row, threshold):
    if threshold == "never" or row["margin"] is None:
        return False
    return threshold == "always" or row["margin"] >= threshold


def score(panel):
    cfg = read(DESIGN)
    questions = cfg["panels"][panel]
    ids = [q["id"] for q in questions]
    if panel != "acquire":
        assert GATE.exists()
    for q in questions:
        i = q["id"]
        f = ROOT / panel / "selection" / f"{i}.json"
        if not f.exists():
            return False
        selection = read(f)
        for a, sf in (
            ("W0", "native_tokens_sha256"),
            ("verified", "student_tokens_sha256"),
        ):
            assert (
                selection[sf] == checked_base(panel, a, q, cfg)["generated_ids_sha256"]
            )
        if any(
            p is not None and not (ROOT / panel / k / f"{i}.json").exists()
            for k, p in selection["items"].items()
        ):
            return False
    gold = read(
        PARENT / "dev-gold.json"
        if panel == "previous"
        else ROOT / (panel + "-gold.json")
    )
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    for q, r, key in samples(panel):
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        i, a = q["id"], r["arm"]
        pos = r.get("point")
        rows[a][i] = {
            "key": key,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[str(i)]),
            "position": pos["at"] if pos else None,
            "margin": pos["teacher_margin"] - r["student_margin"] if pos else None,
            "eos": r["eos"],
            "tokens": r["steps"] - int(r["eos"]),
        }
    available = {a: sorted(rows[a]) for a in KINDS}
    for a in KINDS:
        for i in ids:
            if i not in rows[a]:
                rows[a][i] = rows["verified"][i]

    def apply_gate(threshold):
        return {
            i: rows["arithmetic"][i]
            if act(rows["arithmetic"][i], threshold)
            else rows["verified"][i]
            for i in ids
        }

    if panel == "acquire":
        curve = []
        for threshold in cfg["thresholds"]:
            d = apply_gate(threshold)
            curve.append(
                {
                    "threshold": threshold,
                    "correct": sum(r["correct"] for r in d.values()),
                    "actions": sum(
                        act(r, threshold) for r in rows["arithmetic"].values()
                    ),
                }
            )
        winner = max(curve, key=lambda x: (x["correct"], -x["actions"]))
        freeze(
            GATE,
            {
                "design_sha256": sha(DESIGN),
                "training_panel": panel,
                "curve": curve,
                "rule": winner,
            },
        )
    gate = read(GATE)
    assert gate["design_sha256"] == sha(DESIGN) and gate["training_panel"] == "acquire"
    threshold = gate["rule"]["threshold"]
    rows["gate"] = apply_gate(threshold)
    strata = {}
    for teacher in (False, True):
        for student in (False, True):
            group = [
                i
                for i in ids
                if (rows["W0"][i]["correct"], rows["verified"][i]["correct"])
                == (teacher, student)
            ]
            strata[f"W0={teacher},student={student}"] = {
                "n": len(group),
                "correct": {
                    a: sum(r[i]["correct"] for i in group) for a, r in rows.items()
                },
            }
    pairs = {
        a + " vs verified": math_pair(rows[a], rows["verified"], ids)
        for a in ("W0", *KINDS, "gate")
    }
    common = sorted(set(available["arithmetic"]) & set(available["word"]))
    flips = {
        a: {
            i: {"correct": rows[a][i]["correct"] != rows["verified"][i]["correct"]}
            for i in common
        }
        for a in KINDS
    }
    by_label = {}
    for name, group in (
        ("all_paired", common),
        (
            "opposite_base_correctness",
            [
                i
                for i in common
                if rows["W0"][i]["correct"] != rows["verified"][i]["correct"]
            ],
        ),
        (
            "same_base_correctness",
            [
                i
                for i in common
                if rows["W0"][i]["correct"] == rows["verified"][i]["correct"]
            ],
        ),
        (
            "both_before_last32",
            [
                i
                for i in common
                if rows["verified"][i]["eos"]
                and rows["verified"][i]["tokens"]
                - 1
                - max(rows[a][i]["position"] for a in KINDS)
                >= 32
            ],
        ),
    ):
        if group:
            by_label[name] = {
                "flips": math_pair(flips["arithmetic"], flips["word"], group),
                "accuracy": math_pair(rows["arithmetic"], rows["word"], group),
            }
    changed = {
        a: {i for i in ids if rows[a][i]["correct"] != rows["verified"][i]["correct"]}
        for a in KINDS
    }
    targets = []
    if panel == "acquire":
        for a in KINDS:
            for i in sorted(changed[a]):
                point = read(ROOT / panel / "selection" / f"{i}.json")["items"][a]
                good = rows[a][i]["correct"]
                targets.append(
                    {
                        "id": i,
                        "kind": a,
                        "at": point["at"],
                        "winner": point["teacher" if good else "warm"],
                        "loser": point["warm" if good else "teacher"],
                        "direction": "recover" if good else "preserve",
                        "student_sha256": read(basefile(panel, "verified", i))[
                            "generated_ids_sha256"
                        ],
                    }
                )
    if panel == "previous":
        archive = read(PARENT / "dev-scores.json")["rows"]
        assert all(
            archive[a][str(i)][f] == rows[a][i][f]
            for a in ("W0", "verified")
            for i in ids
            for f in ("key", "correct", "answer", "eos", "tokens")
        )
    save(
        ROOT / (panel + "-scores.json"),
        {
            "design_sha256": sha(DESIGN),
            "gate_sha256": sha(GATE),
            "n": len(ids),
            "threshold": threshold,
            "gate_actions": sum(act(r, threshold) for r in rows["arithmetic"].values()),
            "available": {a: len(v) for a, v in available.items()},
            "correct": {
                a: sum(r["correct"] for r in d.values()) for a, d in rows.items()
            },
            "eos_missing": {
                a: sum(not r["eos"] for r in d.values()) for a, d in rows.items()
            },
            "unresolved": {
                a: sum(r["answer"] is None for r in d.values()) for a, d in rows.items()
            },
            "paired_agreement_with_native": {
                a: sum(
                    r["answer"] is not None
                    and rows["W0"][i]["answer"] is not None
                    and Fraction(r["answer"]) == Fraction(rows["W0"][i]["answer"])
                    for i, r in d.items()
                )
                for a, d in rows.items()
            },
            "strata": strata,
            "pairs": pairs,
            "matched_sites": by_label,
            "actionable_labels": targets,
            "rows": rows,
        },
    )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("acquire", "fresh", "previous"))
    args = parser.parse_args()
    if not score(args.panel):
        parser.exit(1, "generation or blind extraction is still incomplete\n")
