"""Measure the cost of retaining a transaction narrative in unadapted Writer layouts."""

import argparse
from fractions import Fraction

import numpy as np

from writer_amount_ledger import DESIGN as LONG
from writer_amount_ledger import PANELS, PREVIOUS
from writer_amount_story import DESIGN as SHORT
from writer_amount_story import ROOT as PARENT
from writer_followup import LAYOUTS, read, save
from writer_kv23 import RUN
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = PARENT / "layout-control"
DESIGN = ROOT / "design.json"
ARMS = ("W0", "W2", "W8")


def prepare():
    cfg = read(SHORT)["panels"]
    long = read(LONG)["panels"]
    panels = {}
    for p in PANELS:
        full = {q["id"]: q for q in long[p]}
        panels[p] = []
        for short in cfg[p]:
            for which, q in (("short", short), ("long", full[short["id"]])):
                panels[p].append(
                    {**q, "id": short["base_id"] + "-" + which, "context": which}
                )
    freeze(
        DESIGN,
        {
            "long_sha256": sha(LONG),
            "short_sha256": sha(SHORT),
            "short_report": sha(PARENT / "report.json"),
            "layout_report": sha(RUN / "scenario-layouts" / "report.json"),
            "panels": panels,
            "primary": "Post hoc follow-up. Same full transaction and ledger-only prompts in the unadapted W0, W2 and W8 layouts, all 24 layers, no fit. On 24 rewritten inventories compare (short minus long accuracy in W8) minus (short minus long accuracy in W0), paired by inventory across both sale scopes. Report W2 and seen 16 inventories descriptively. Match exact prompt and device to five adapted controls. No selection or confirmation evaluation.",
        },
    )


def source(a):
    return None


def worker(s, slot):
    qs = read(DESIGN)["panels"]
    j = slot % len(ARMS)
    for a in ARMS[j:] + ARMS[:j]:
        generate_arm(
            s,
            a,
            PANELS,
            ROOT,
            sha(DESIGN),
            None,
            get_questions=qs.__getitem__,
            layout=a,
        )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(
        DESIGN,
        ROOT / "raw",
        ARMS,
        source,
        {p: "cashlayout-" + p + "-" for p in PANELS},
        partial,
        layouts={a: LAYOUTS[a] for a in ARMS},
    )


def score():
    from answer_recovery import extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval

    if len(list((ROOT / "raw").glob("*/*/*.json"))) != 480:
        return False
    cfg = read(DESIGN)
    assert all(
        cfg[key] == sha(f)
        for key, f in (
            ("long_sha256", LONG),
            ("short_sha256", SHORT),
            ("short_report", PARENT / "report.json"),
            ("layout_report", RUN / "scenario-layouts" / "report.json"),
        )
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    old = {
        key: {p: {q["id"]: q for q in qs} for p, qs in read(d)["panels"].items()}
        for key, d in (("long", LONG), ("short", SHORT))
    }
    gold = read(PREVIOUS / "gold.json")
    blind = blind_readings()
    used = set()
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    for q, r, k in samples():
        p = r["panel"]
        a = r["arm"]
        orig = old[q["context"]][p][q["base_id"] + "-verified-amounts"]
        assert all(
            q[key] == orig[key] for key in ("question", "ids", "site", "role", "case")
        )
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        if k in blind:
            used.add(k)
        ans = v["answer"]
        rows[p][a][q["id"]] = {
            "answer": ans,
            "correct": ans is not None
            and Fraction(ans) == Fraction(gold[p][q["base_id"]]),
            "key": k,
            "eos": r["eos"],
            "steps": r["steps"],
            "evidence": v["evidence"],
        }
    totals = {}
    comparisons = {}
    for p, qs in cfg["panels"].items():
        cases = list(dict.fromkeys(q["case"] for q in qs))
        totals[p] = {}
        comparisons[p] = {}
        ds = {}
        for a, d in rows[p].items():
            for context in ("short", "long"):
                ds[a, context] = np.array(
                    [
                        [
                            int(d[q["id"]]["correct"])
                            for q in qs
                            if q["case"] == c and q["context"] == context
                        ]
                        for c in cases
                    ]
                )
                assert ds[a, context].shape == (len(cases), 2)
            delta = ds[a, "short"] - ds[a, "long"]
            totals[p][a] = {
                **interval(delta.mean(axis=1)),
                "short": int(ds[a, "short"].sum()),
                "long": int(ds[a, "long"].sum()),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        for a, b in (("W8", "W0"), ("W2", "W0"), ("W8", "W2")):
            diffs = {c: ds[a, c] - ds[b, c] for c in ("long", "short")}
            comp = {
                c: {
                    **interval(v.mean(axis=1)),
                    "gains": int((v > 0).sum()),
                    "losses": int((v < 0).sum()),
                }
                for c, v in diffs.items()
            }
            comp["short_minus_long_interaction"] = interval(
                (diffs["short"] - diffs["long"]).mean(axis=1)
            )
            comparisons[p][a + " vs " + b] = comp
    count, keys = verified_packets("cashlayout*-input.jsonl")
    assert keys == used
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "generations": 480,
            "blind_answers": len(keys),
            "packets": count,
            "totals": totals,
            "paired": comparisons,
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
            raise SystemExit("Awaiting final answers")
    else:
        worker(a.action, a.slot)
