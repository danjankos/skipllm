"""Remove only the transaction narrative from a verified two-amount ledger prompt."""

import argparse
from fractions import Fraction

import numpy as np

from writer_amount_ledger import ARMS, PANELS, PREVIOUS, source
from writer_amount_ledger import DESIGN as LONG
from writer_amount_ledger import ROOT as PARENT
from writer_followup import read, save
from writer_kv23 import RUN
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = PARENT / "ledger-only"
DESIGN = ROOT / "design.json"


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    panels = {}
    for p, qs in read(LONG)["panels"].items():
        panels[p] = []
        for q in qs:
            if q["task"] != "net" or q["condition"] != "verified-amounts":
                continue
            story, sep, tail = q["question"].partition(" The ledger records that ")
            assert (
                sep
                and story
                and tail.endswith(
                    "What was the net expenditure in dollars after this resale?"
                )
            )
            text = sep.lstrip() + tail
            panels[p].append({**q, "question": text, "ids": chat_ids(tok, text)})
    assert [len(panels[p]) for p in PANELS] == [32, 48]
    freeze(
        DESIGN,
        {
            "parent_design": sha(LONG),
            "parent_report": sha(PARENT / "report.json"),
            "parent_scores": sha(PARENT / "scores.json"),
            "panels": panels,
            "primary": "Post hoc diagnosis of errors with two correct supplied amounts. Remove only original narrative, leaving the identical ledger sentence, operand order, question and calculation instruction. Correct final net on 24 rewritten inventories, matched scopes and hardware, averaged over three-target orders; seen 16 inventories and the other three checkpoints descriptive. No new fit or confirmation-set access.",
        },
    )


def worker(s, slot):
    qs = read(DESIGN)["panels"]
    j = slot % len(ARMS)
    for a in ARMS[j:] + ARMS[:j]:
        generate_arm(
            s, a, PANELS, ROOT, sha(DESIGN), source(a), get_questions=qs.__getitem__
        )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(
        DESIGN,
        ROOT / "raw",
        ARMS,
        source,
        {p: "cashshort-" + p + "-" for p in PANELS},
        partial,
    )


def score():
    from answer_recovery import extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval

    if len(list((ROOT / "raw").glob("*/*/*.json"))) != 400:
        return False
    cfg = read(DESIGN)
    assert (sha(LONG), sha(PARENT / "report.json"), sha(PARENT / "scores.json")) == (
        cfg["parent_design"],
        cfg["parent_report"],
        cfg["parent_scores"],
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    long = read(PARENT / "scores.json")
    original = {p: {q["id"]: q for q in qs} for p, qs in read(LONG)["panels"].items()}
    gold = read(PREVIOUS / "gold.json")
    blind = blind_readings()
    seen = set()
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    for q, r, k in samples():
        p, a = r["panel"], r["arm"]
        old = read(PARENT / "raw" / p / a / (q["id"] + ".json"))
        assert all(
            r[h] == old[h]
            for h in (
                "id",
                "gpu",
                "site",
                "sources",
                "checkpoint_sha256",
                "depth",
                "mode",
            )
        )
        assert original[p][q["id"]]["question"].endswith(" " + q["question"])
        val = blind.get(k) or extract(r)
        if val is None:
            return False
        if k in blind:
            seen.add(k)
        ans = val["answer"]
        rows[p][a][q["id"]] = {
            "answer": ans,
            "short_correct": ans is not None
            and Fraction(ans) == Fraction(gold[p][q["base_id"]]),
            "long_correct": long[p][a][q["id"]]["correct"],
            "steps": r["steps"],
            "eos": r["eos"],
            "evidence": val["evidence"],
            "key": k,
        }
    totals = {}
    average = {}
    for p, qs in cfg["panels"].items():
        cases = list(dict.fromkeys(q["case"] for q in qs))
        totals[p] = {}
        ds = {}
        for a, d in rows[p].items():
            delta = np.array(
                [
                    [
                        int(d[q["id"]]["short_correct"])
                        - int(d[q["id"]]["long_correct"])
                        for q in qs
                        if q["case"] == c
                    ]
                    for c in cases
                ]
            )
            assert delta.shape == (len(cases), 2)
            ds[a] = delta.mean(axis=1)
            totals[p][a] = {
                **interval(ds[a]),
                "short": sum(r["short_correct"] for r in d.values()),
                "long": sum(r["long_correct"] for r in d.values()),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "truncated": sum(not r["eos"] for r in d.values()),
            }
        average[p] = interval((ds["three-a"] + ds["three-b"]) / 2)
    packets, keys = verified_packets("cashshort*-input.jsonl")
    assert seen == keys
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "generations": 400,
            "totals": totals,
            "three_target_effect": average,
            "blind_answers": len(keys),
            "packets": packets,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score", "local", "diamond", "x570"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "score":
        if not score():
            raise SystemExit("Awaiting answers or blind readings")
    else:
        worker(a.action, a.slot)
