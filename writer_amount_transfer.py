"""Replay training prompts and change the wording of the same unseen transactions."""

import argparse
import random

from writer_amount_training import ARMS as FULL
from writer_amount_training import DESIGN as MAIN_DESIGN
from writer_amount_training import PLAN as MAIN_PLAN
from writer_amount_training import ROOT as MAIN
from writer_amount_training import TASKS, TEST, TRAIN, problem, site, source
from writer_followup import read, save
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = MAIN / "wording"
DESIGN = ROOT / "design.json"
ARMS = FULL[1:]
PREFIX = {"seen": "amt-seen-", "rewritten": "amt-phrasing-"}


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cfg = read(MAIN_DESIGN)
    plan = read(MAIN_PLAN)
    train = {(r["case"], r["role"], r["slot"]): r for r in plan["rows"]}
    test = {r["id"]: r for r in cfg["panels"]["transactions"]}
    rng = random.Random(27113027)
    seen = []
    for j in range(8):
        seen.extend(
            rng.sample(
                sorted(
                    i
                    for i, r in cfg["cases"].items()
                    if i.startswith("train") and r["domain"] == j
                ),
                2,
            )
        )
    unseen = [
        i for i, r in cfg["cases"].items() if i.startswith("dev") and not r["multi"]
    ]
    panels = {}
    gold = {}
    for p, cases, words in (("seen", seen, TRAIN), ("rewritten", unseen, TEST)):
        rows = []
        gold[p] = {}
        for n, c in enumerate(cases):
            fact = cfg["cases"][c]
            assert fact["marked"] == 1
            for role in ("marked", "other"):
                stem, qs, vals, _ = problem(
                    words[fact["domain"]], fact["numbers"], 1, role, fact["form"], False
                )
                for task in TASKS:
                    i = c + "-" + role + "-" + task
                    text = stem + " " + qs[task]
                    ids = chat_ids(tok, text)
                    if p == "seen":
                        seq = train[(c, role, task)]["three"]
                        assert seq["ids"][: seq["first"] + 1] == ids
                        device = site(n)
                    else:
                        assert test[i]["question"] != text
                        device = test[i]["site"]
                    rows.append(
                        {
                            "id": i,
                            "question": text,
                            "ids": ids,
                            "case": c,
                            "role": role,
                            "task": task,
                            "site": device,
                        }
                    )
                    gold[p][i] = str(vals[task])
        panels[p] = rows
    assert len(panels["seen"]) == 96 and len(panels["rewritten"]) == 144
    freeze(ROOT / "gold.json", gold)
    freeze(
        DESIGN,
        {
            "panels": panels,
            "plan_sha256": sha(MAIN_PLAN),
            "main_design": sha(MAIN_DESIGN),
            "gold_sha256": sha(ROOT / "gold.json"),
            "protocol": "Secondary tests fixed before trained generations were scored. Evaluate the warm base and all four checkpoints. Seen uses all three independent requested amounts from 16 of the 64 training inventories (2 per domain); these are the exact triple-target prompts. Rewritten translates all 24 held-out single-marked inventories to the training sentence and question templates, preserving the name, domain vocabulary, numbers, sale scope, gold, device and answer protocol of the primary test. Changes to stem and question wording are bundled. Compute paired changes against the same facts under held-out wording; assess whether fit on known prompts carries over. No model or hyperparameter selection.",
        },
    )


def worker(s, slot):
    cfg = read(DESIGN)
    j = slot % len(ARMS)
    for a in ARMS[j:] + ARMS[:j]:
        generate_arm(
            s,
            a,
            ("seen", "rewritten") if slot % 2 else ("rewritten", "seen"),
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=cfg["panels"].__getitem__,
        )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(DESIGN, ROOT / "raw", ARMS, source, PREFIX, partial)


def score():
    from fractions import Fraction

    import numpy as np

    from answer_recovery import extract
    from writer_amount_score import evaluate
    from writer_kv23 import RUN
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval

    if (
        len(list((ROOT / "raw").glob("*/*/*.json"))) != 1200
        or not (MAIN / "report.json").exists()
    ):
        return False
    cfg = read(DESIGN)
    gold = read(ROOT / "gold.json")
    b = blind_readings()
    assert (
        cfg["plan_sha256"] == sha(MAIN_PLAN)
        and cfg["main_design"] == sha(MAIN_DESIGN)
        and cfg["gold_sha256"] == sha(ROOT / "gold.json")
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    original = read(MAIN / "scores.json")["transactions"]
    main_gold = read(MAIN / "gold.json")["transactions"]
    assert read(MAIN / "report.json")["scores_sha256"] == sha(MAIN / "scores.json")
    rows = {p: {a: {} for a in ARMS} for p in cfg["panels"]}
    for q, r, k in samples():
        v = b.get(k) or extract(r)
        if v is None:
            return False
        p = r["panel"]
        a = r["arm"]
        i = q["id"]
        ans = v["answer"]
        rows[p][a][i] = {
            "answer": ans,
            "evidence": v["evidence"],
            "key": k,
            "correct": ans is not None and Fraction(ans) == Fraction(gold[p][i]),
            "steps": r["steps"],
            "eos": r["eos"],
        }
        if p == "rewritten":
            m = read(MAIN / "raw/transactions" / a / (i + ".json"))
            assert (
                all(
                    r[h] == m[h]
                    for h in (
                        "arm",
                        "site",
                        "gpu",
                        "checkpoint_sha256",
                        "sources",
                        "depth",
                    )
                )
                and gold[p][i] == main_gold[i]
            )
    store = {}
    bits = {}
    for p in ("seen", "rewritten", "same_facts_main"):
        ref = "rewritten" if p == "same_facts_main" else p
        keys = list(dict.fromkeys(q["case"] for q in cfg["panels"][ref]))
        store[p] = {}
        bits[p] = {}
        for a in ARMS:
            vals = original[a] if p == "same_facts_main" else rows[p][a]
            metrics = {}
            for c in keys:
                for role in ("marked", "other"):
                    stem = c + "-" + role + "-"
                    xx = [vals[stem + t] for t in TASKS]
                    for k, v in evaluate(xx, gold[ref][stem + "net"]).items():
                        metrics.setdefault(k, {}).setdefault(c, []).append(int(v))
            store[p][a] = {
                k: sum(sum(v) for v in d.values()) for k, d in metrics.items()
            }
            bits[p][a] = {k: np.array([d[i] for i in keys]) for k, d in metrics.items()}
    comparisons = {}
    for p, data in bits.items():
        comparisons[p] = {}
        for metric in data["verified"]:
            comps = {}
            for left, right in (
                ("three", "net"),
                ("three", "verified"),
                ("net", "verified"),
            ):
                ds = []
                by = {}
                for o in ("a", "b"):
                    diff = (
                        data[left + "-" + o][metric]
                        - data[right if right == "verified" else right + "-" + o][
                            metric
                        ]
                    )
                    ds.append(diff.mean(axis=1))
                    by[o] = {
                        "gains": int((diff > 0).sum()),
                        "losses": int((diff < 0).sum()),
                    }
                comps[f"{left} vs {right}"] = {
                    **interval(np.mean(ds, axis=0)),
                    "by_order": by,
                }
            comparisons[p][metric] = comps
    wording = {}
    for a in ARMS:
        x = bits["rewritten"][a]["all_three"] - bits["same_facts_main"][a]["all_three"]
        wording[a] = {
            **interval(x.mean(axis=1)),
            "gains": int((x > 0).sum()),
            "losses": int((x < 0).sum()),
        }
    packets, keys = verified_packets("amword*-input.jsonl")
    assert keys.issubset(
        {
            v["key"]
            for ds in rows.values()
            for d in ds.values()
            for v in d.values()
            if v["key"] in b
        }
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "primary_report_sha256": sha(MAIN / "report.json"),
            "generations": 1200,
            "counts": store,
            "comparisons": comparisons,
            "rewritten_minus_main": wording,
            "blind_packets": packets,
            "blind_answers": len(keys),
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score", "local", "x570", "diamond"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "score":
        if not score():
            raise SystemExit("Awaiting completed main report or blind answers")
    else:
        worker(a.action, a.slot)
