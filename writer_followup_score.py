"""Read free generations blind, lock the validation winner, then evaluate paired final answers."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy.stats import binomtest

from answer_recovery import answer_key, checked_reading, extract, jsonlines
from writer_followup import FAMILY, LAYOUTS, RUN, config, read, save, tasks
from writer_placement import aggregate
from writer_result import paired


def records(split, partial=False):
    for site in ("local", "diamond", "x570"):
        for name, q, arm in tasks(site):
            if name != split:
                continue
            path = RUN / split / arm / f"{q['id']}.json"
            if partial and not path.exists():
                continue
            r = read(path)
            sources, depth, mode = config(arm)
            gpu = {"local": "4090", "diamond": "MI250", "x570": "9700"}[site]
            assert r["id"] == q["id"] and r["arm"] == arm and gpu in r["gpu"]
            assert tuple(r["sources"]) == sources and (r["depth"], r["mode"]) == (
                depth,
                mode,
            )
            key = answer_key(f"qwen-{split}-{q['id']}", r["text"])
            yield arm, q, r, key


def review(split, tag):
    folder = RUN / "readings"
    folder.mkdir(exist_ok=True)
    used = {r["id"] for p in folder.glob("*-input.jsonl") for r in jsonlines(p)}
    new = {}
    for _, q, r, key in records(split, True):
        if key not in used and extract(r) is None:
            new[key] = {"id": key, "question": q["question"], "output": r["text"]}
    for i, who in enumerate(("answers", "math", "text")):
        batch = sorted(new)[i::3]
        if batch:
            with (folder / f"{tag}-{who}-input.jsonl").open("x") as f:
                for key in batch:
                    print(json.dumps(new[key], ensure_ascii=False), file=f)
    print("new blind readings", len(new))


def score(split):
    readings = {}
    for p in (RUN / "readings").glob("*-output.jsonl"):
        original = {
            r["id"]: r["output"]
            for r in jsonlines(p.with_name(p.name.replace("-output", "-input")))
        }
        rows = jsonlines(p)
        assert (
            len(rows) == len(original) and {r["id"] for r in rows} == original.keys()
        ), p.name
        readings.update({r["id"]: checked_reading(r, original[r["id"]]) for r in rows})
    corrections = RUN / "readings" / "adjudicated.jsonl"
    if corrections.exists():
        for row in jsonlines(corrections):
            assert row["id"] in readings
            readings[row["id"]] = row
    results = defaultdict(dict)
    gold = read(RUN / "gold.json")
    for arm, q, r, k in records(split):
        v = None if k in readings else extract(r)
        if v is None:
            v = checked_reading({"id": k, **readings[k]}, r["text"])
        g = gold[f"{split}/{q['id']}"]
        results[arm][q["id"]] = {
            "correct": v["answer"] is not None and Fraction(v["answer"]) == Fraction(g),
            "answer": v["answer"],
            "gold": g,
            "evidence": v["evidence"],
            "key": k,
            "eos": r["eos"],
            "steps": r["steps"],
            "gpu": r["gpu"],
        }
    return results


def summarize(rows):
    return {
        a: {
            "n": len(v),
            "correct": sum(x["correct"] for x in v.values()),
            "unresolved": sum(x["answer"] is None for x in v.values()),
            "eos": sum(x["eos"] for x in v.values()),
        }
        for a, v in rows.items()
    }


def select():
    res = score("val")
    info = summarize(res)
    assert set(info) == set(LAYOUTS) and all(r["n"] == 48 for r in info.values())
    text = read(RUN / "placement-text.json")["val"]
    kl = {a: aggregate(r)["kl"] for a, r in text.items()}
    winner = min(FAMILY, key=lambda a: (-info[a]["correct"], kl[a], int(a[1:])))
    value = {"winner": winner, "val": info, "val_kl": kl, "rows": res}
    if (RUN / "selection.json").exists():
        assert read(RUN / "selection.json") == json.loads(json.dumps(value))
    save(RUN / "selection.json", value)
    print(winner, info)


def math_pair(left, right, ids=None):
    ids = sorted(set(left) & set(right)) if ids is None else list(ids)
    wins = sum(left[i]["correct"] and not right[i]["correct"] for i in ids)
    losses = sum(right[i]["correct"] and not left[i]["correct"] for i in ids)
    delta = np.array([int(left[i]["correct"]) - int(right[i]["correct"]) for i in ids])
    sample = (
        np.random.default_rng(271178)
        .choice(delta, (20000, len(ids)), replace=True)
        .mean(1)
    )
    return {
        "n": len(ids),
        "left_correct": sum(left[i]["correct"] for i in ids),
        "right_correct": sum(right[i]["correct"] for i in ids),
        "wins": wins,
        "losses": losses,
        "delta": (wins - losses) / len(ids),
        "paired_bootstrap95": np.quantile(sample, [0.025, 0.975]).tolist(),
        "mcnemar_exact_p": float(binomtest(wins, wins + losses).pvalue)
        if wins + losses
        else 1.0,
    }


def report():
    winner = read(RUN / "selection.json")["winner"]
    txt = read(RUN / "memory-text.json")
    places = read(RUN / "placement-text.json")
    rows = score("test")
    pairs = {}

    def compare(a, b):
        pairs[f"{a} vs {b}"] = math_pair(rows[a], rows[b])

    for d in (20, 22, 24):
        own = "W2" if d == 24 else f"own-{d}"
        for m in ("both", "gdn", "kv"):
            compare(f"{m}-{d}", own)
        compare(f"both-{d}", f"kv-{d}")
        compare(f"both-{d}", f"gdn-{d}")
    for a in dict.fromkeys(
        ("W2", "W3", "W7", "W8", winner, "both-20", "both-22", "both-24")
    ):
        compare(a, "W0")
    for a in ("W11", "W12"):
        compare(a, "W8")
        compare(a, "W0")
    for d in (20, 22):
        compare(f"exact-{d}", f"both-{d}")
        compare(f"exact-{d}", "W0")
    for d in (21, 22, 23):
        compare(f"tail-{d}", f"own-{d}")
        compare(f"tail-{d}", "W0")
    for d in (20, 21, 22, 23):
        compare(f"own-{d}", "W2")
    for a, b in [
        (winner, "W2"),
        ("W7", "W2"),
        ("W8", "W2"),
        ("W7", "W3"),
        ("W8", "W3"),
        ("both-20", "both-24"),
        ("both-22", "both-24"),
    ]:
        compare(a, b)
    first = [q["id"] for q in read(RUN / "design.json")["panels"]["test"][:32]]
    matched = {a: sum(r[i]["correct"] for i in first) for a, r in rows.items()}
    assert all(
        len(r)
        == (
            32
            if a[:3] in ("gdn", "kv-")
            or a
            in (
                "own-21",
                "own-23",
                "exact-20",
                "exact-22",
                "tail-21",
                "tail-22",
                "tail-23",
            )
            else 96
        )
        for a, r in rows.items()
    )
    interactions = {}
    for d in (20, 22, 24):
        own = "W2" if d == 24 else f"own-{d}"
        effects = np.array(
            [
                int(rows[f"both-{d}"][i]["correct"])
                - int(rows[f"kv-{d}"][i]["correct"])
                - int(rows[f"gdn-{d}"][i]["correct"])
                + int(rows[own][i]["correct"])
                for i in first
            ]
        )
        boot = (
            np.random.default_rng(271178)
            .choice(effects, (20000, len(effects)), replace=True)
            .mean(1)
        )
        interactions[str(d)] = {
            "n": len(first),
            "both_minus_kv_minus_gdn_plus_own": float(effects.mean()),
            "paired_bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    placement_val = read(RUN / "selection.json")["val"]
    math_totals = summarize(rows)
    r9700 = read(RUN / "r9700" / "placement-text.json")["summary"]

    def frontier(scores):
        arms = [a for a in LAYOUTS if a != "W0" and a in scores]
        optional = {a: 24 - max(LAYOUTS[a]) for a in arms}
        return [
            a
            for a in arms
            if not any(
                scores[b] >= scores[a]
                and optional[b] >= optional[a]
                and (scores[b] > scores[a] or optional[b] > optional[a])
                for b in arms
            )
        ]

    frontier_info = {
        "axes": "Full-depth quality and maximum number of optional Readers; mathematical equality retained as ties.",
        "validation_final_math": frontier(
            {a: v["correct"] for a, v in placement_val.items()}
        ),
        "confirmation_final_math_measured_layouts": frontier(
            {a: v["correct"] for a, v in math_totals.items() if a in LAYOUTS}
        ),
        "text_top1": frontier({a: v["top1"] for a, v in places["summary"].items()}),
    }
    bank = read(RUN / "bank-probe.json")["test"]
    amd_banks = read(RUN / "r9700" / "bank-probe.json")["test"]["paired_vs_W8"]
    bank_contrast = paired(bank["rows"]["bank23@16"], bank["rows"]["bank22@16"])
    t_pairs = {}
    for a in ("W7", "W8", "W9", "W10", "W11", "W12"):
        for b in ("W2", "W3"):
            t_pairs[f"{a} vs {b}"] = paired(places["test"][a], places["test"][b])
    for d in (20, 22, 24):
        for m in ("both", "kv", "gdn"):
            t_pairs[f"{m}-{d} vs own-{d}"] = paired(
                txt["rows"][f"{m}-{d}"], txt["rows"][f"own-{d}"]
            )
    save(
        RUN / "report.json",
        {
            "validation_winner": winner,
            "test_layouts": {
                a: {
                    "max_source": max(src) if src else None,
                    "optional_readers": 24 - max(src) if src else 0,
                    "top1_4090": places["summary"][a]["top1"],
                    "top1_r9700": r9700[a]["top1"],
                    "val_correct": placement_val[a]["correct"],
                    "confirmation": math_totals.get(a),
                }
                for a, src in LAYOUTS.items()
            },
            "tail_text": read(RUN / "tail-text.json")["summary"],
            "bank_source_effects": bank["paired_vs_W8"],
            "bank_source_effects_r9700": amd_banks,
            "tail_profile_4090": read(RUN / "path-latency.json"),
            "tail_profile_r9700": read(RUN / "r9700" / "path-latency.json"),
            "bank23_vs_bank22_same_source_move": bank_contrast,
            "math": math_totals,
            "matched_first32": matched,
            "pairs": pairs,
            "math_memory_interactions": interactions,
            "frontier": frontier_info,
            "math_rows": rows,
            "placement_text": places["summary"],
            "memory_text": txt["summary"],
            "text_pairs": t_pairs,
            "profile": read(RUN / "latency.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["review", "select", "report"])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--tag", default="batch")
    a = p.parse_args()
    if a.action == "review":
        if a.split == "test" and not (RUN / "selection.json").exists():
            raise ValueError("Lock validation selection first")
        review(a.split, a.tag)
    elif a.action == "select":
        select()
    else:
        report()
