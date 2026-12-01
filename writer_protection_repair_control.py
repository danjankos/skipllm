"""Repair-only control for the two GSM8K panels of the training-order replications."""

import argparse
import time
from fractions import Fraction

from answer_recovery import answer_key
from writer_followup import read, save
from writer_kv23 import W8
from writer_protection import train
from writer_protection_seeds import (
    DESIGN,
    ORDERS,
    ORIGINAL,
    ROOT,
    generate_arm,
    questions,
)
from writer_task_policy import freeze, sha

FOLDER = ROOT / "repair-control"
SPEC = FOLDER / "design.json"
PANELS = ("fresh512", "repeat768")
ARMS = ("repair", "repair-a", "repair-b")


def arms(panel):
    return ARMS if panel == "fresh512" else ARMS[1:]


def folder(a):
    return ORIGINAL if a == "repair" else FOLDER / a.split("-")[1]


def prepare():
    cfg = read(DESIGN)
    freeze(
        SPEC,
        {
            "parent_sha256": sha(DESIGN),
            "plans": {s: sha(ROOT / s / "plan.json") for s in ORDERS},
            "original_repair": sha(ORIGINAL / "repair.safetensors"),
            "warm_sha256": cfg["warm_sha256"],
            "status": "Exploratory control added after reading the two primary protected-versus-matched GSM8K comparisons and before scoring any new repair-only math trajectory. Same two panels and data orders, final weights. All arms read the same 55 prefixes and rehearsal, but repair-only uses just 27 causal repair labels per epoch. Existing original repair result on repeat768 is reused. Evaluate original order and both new orders vs the same warm model and the corresponding protected and matched models. This comparison changes the additional 14 supervised positions and their count.",
        },
    )


def worker(site, slot):
    fingerprint = sha(SPEC)
    order = ARMS[slot:] + ARMS[:slot]
    for a in order:
        root = folder(a)
        while not (root / "repair-train.json").exists():
            time.sleep(3)
        generate_arm(
            site,
            a,
            [p for p in PANELS if a in arms(p)],
            FOLDER,
            fingerprint,
            (root, "repair"),
        )


def samples(panel, partial=False):
    fp = sha(SPEC)
    digests = {}
    for a in arms(panel):
        f = folder(a) / "repair-train.json"
        if f.exists():
            digests[a] = read(f)["checkpoint_sha256"]
    for q in questions(panel):
        i = q["id"]
        for a in arms(panel):
            f = FOLDER / "raw" / panel / a / (str(i) + ".json")
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["id"],
                r["site"],
                r["panel"],
                r["arm"],
                r["design_sha256"],
                r["checkpoint_sha256"],
            ) == (i, q["site"], panel, a, fp, digests[a])
            assert (
                tuple(r["sources"]) == W8
                and r["depth"] == 24
                and 0 < r["steps"] <= 2048
                and (r["eos"] or r["steps"] == 2048)
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            yield q, r, answer_key(f"qwen-retention-train-{i}", r["text"])


def score(panel):
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings
    from writer_protection_seed_score import panel_gold

    qs = questions(panel)
    ids = [str(q["id"]) for q in qs]
    if any(
        not (FOLDER / "raw" / panel / a / (i + ".json")).exists()
        for i in ids
        for a in arms(panel)
    ):
        return False
    main = read(ROOT / (panel + "-scores.json"))
    rows = dict(main["rows"])
    bl = blind_readings()
    gold = panel_gold(panel)
    for q, r, k in samples(panel):
        v = bl.get(k) or extract(r)
        if v is None:
            return False
        i = str(q["id"])
        rows.setdefault(r["arm"], {})[i] = {
            "answer": v["answer"],
            "key": k,
            "evidence": v["evidence"],
            "eos": r["eos"],
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[i]),
        }
    if panel == "repeat768":
        rows["repair"] = read(ORIGINAL / "new-scores.json")["rows"]["repair"]
    assert all(set(d) == set(ids) for d in rows.values())
    pairs = {}
    for suffix in ("", "-a", "-b"):
        a = "repair" + suffix
        for left, right in (
            (a, "verified"),
            ("protected" + suffix, a),
            ("matched" + suffix, a),
        ):
            pairs[left + " vs " + right] = math_pair(rows[left], rows[right], ids)
    save(
        FOLDER / (panel + "-scores.json"),
        {
            "design_sha256": sha(SPEC),
            "parent_scores_sha256": sha(ROOT / (panel + "-scores.json")),
            "correct": {
                a: sum(x["correct"] for x in d.values()) for a, d in rows.items()
            },
            "pairs": pairs,
            "rows": {a: rows[a] for a in ARMS},
        },
    )
    return True


def audit():
    from writer_protection_score import verified_packets
    from writer_protection_seed_score import averaged_interval, panel_gold

    cfg = read(SPEC)
    assert cfg["parent_sha256"] == sha(DESIGN) and cfg["original_repair"] == sha(
        ORIGINAL / "repair.safetensors"
    )
    training = {}
    for s in ORDERS:
        f = FOLDER / s
        d = read(f / "repair-train.json")
        assert (
            d["checkpoint_sha256"] == sha(f / "repair.safetensors")
            and d["warm_sha256"] == cfg["warm_sha256"]
        )
        assert (
            d["plan_sha256"] == cfg["plans"][s] == sha(ROOT / s / "plan.json")
            and d["design_sha256"] == sha(DESIGN)
            and sum(d["scope"].values()) == 19005440
            and d["steps"] == 660
        )
        assert (
            d["initial_logits_exact"]
            and d["installed_final_logits_exact"]
            and d["counts"]
            == {"input_tokens": 160934, "kl_positions": 21120, "math_ce_positions": 108}
        )
        training[s] = {k: d[k] for k in ("checkpoint_sha256", "gpu_seconds", "counts")}
    packets, keys = verified_packets("orfx*-input.jsonl")
    n = len(list((FOLDER / "raw").glob("*/*/*.json")))
    assert n == 3072
    results = {p: read(FOLDER / (p + "-scores.json")) for p in PANELS}
    assert all(
        d["parent_scores_sha256"] == sha(ROOT / (p + "-scores.json"))
        and d["design_sha256"] == sha(SPEC)
        for p, d in results.items()
    )
    comparisons = {}
    for p, d in results.items():
        gold = panel_gold(p)
        ids = [str(q["id"]) for q in questions(p)]
        for a, rows in d["rows"].items():
            assert set(rows) == set(ids)
            assert all(
                v["correct"]
                == (
                    v["answer"] is not None
                    and Fraction(v["answer"]) == Fraction(gold[i])
                )
                for i, v in rows.items()
            )
            assert d["correct"][a] == sum(v["correct"] for v in rows.values())
        all_rows = read(ROOT / (p + "-scores.json"))["rows"] | d["rows"]
        comparisons[p] = {}
        for left, right in (
            ("repair", "verified"),
            ("protected", "repair"),
            ("matched", "repair"),
        ):
            pairs = [
                (left + "-" + s, right if right == "verified" else right + "-" + s)
                for s in ORDERS
            ]
            comparisons[p][left + " vs " + right] = averaged_interval(
                all_rows, ids, p, order_pairs=pairs, bounds=[0.025, 0.975]
            )
    assert read(ROOT / "report.json")["official_gate_open"] is False
    save(
        FOLDER / "report.json",
        {
            "design_sha256": sha(SPEC),
            "primary_report_sha256": sha(ROOT / "report.json"),
            "scores_sha256": {p: sha(FOLDER / (p + "-scores.json")) for p in PANELS},
            "correct": {p: d["correct"] for p, d in results.items()},
            "training": training,
            "exploratory_paired_95": comparisons,
            "new_generations": n,
            "blind_packets": packets,
            "blind_readings": len(keys),
            "official_gate_open": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("prepare", "train", "local", "diamond", "x570", *PANELS, "audit"),
    )
    p.add_argument("target", nargs="?")
    arg = p.parse_args()
    if arg.action == "prepare":
        prepare()
    elif arg.action == "train":
        if arg.target not in ORDERS:
            p.error("supply a training order")
        train(
            "repair",
            folder=FOLDER / arg.target,
            design=DESIGN,
            plan_file=ROOT / arg.target / "plan.json",
        )
    elif arg.action == "audit":
        audit()
    elif arg.action in PANELS:
        if not score(arg.action):
            p.exit(1, "Waiting for generation or blind reading.\n")
    else:
        worker(arg.action, int(arg.target))
