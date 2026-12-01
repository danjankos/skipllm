"""Evaluate final answers with verified or self-reported monetary operands."""

import argparse
from fractions import Fraction

from writer_amount_training import DESIGN as MAIN_DESIGN
from writer_amount_training import ROOT as MAIN
from writer_amount_training import TASKS, source
from writer_amount_transfer import ARMS
from writer_amount_transfer import DESIGN as WORDS
from writer_amount_transfer import ROOT as PREVIOUS
from writer_followup import read, save
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = MAIN / "monetary-operands"
DESIGN = ROOT / "design.json"
ROUTES = ROOT / "self-prompts.json"
CONDITIONS = ("reminder", "verified-amounts")
PANELS = ("seen", "rewritten")


def add_ledger(q, pair, sale_first):
    stem, sep, ask = q.rpartition("?")
    assert sep and not ask
    cut = stem.rfind(". ") + 1
    assert cut > 1
    parts = (
        (
            "the inventory purchase was entered in the ledger",
            "the resale receipt was entered in the ledger",
        )
        if pair is None
        else (
            f"the entire inventory purchase cost ${pair[0]}",
            f"the resale brought in ${pair[1]}",
        )
    )
    return (
        q[:cut]
        + " The ledger records that "
        + " and that ".join(parts[::-1] if sale_first else parts)
        + "."
        + q[cut:]
    )


def prepare():
    from transformers import AutoTokenizer

    from writer_self_counts import integer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    old = read(WORDS)["panels"]
    gold = read(PREVIOUS / "gold.json")
    schedules = {}
    shared = {}
    routes = {}
    for p, base in old.items():
        cases = list(dict.fromkeys(q["case"] for q in base))
        schedules[p] = {
            c: {r: bool((i + (r == "other")) % 2) for r in ("marked", "other")}
            for i, c in enumerate(cases)
        }
        shared[p] = []
        routes[p] = {a: [] for a in ARMS}
        for q in base:
            i = q["id"]
            stem = i.rsplit("-", 1)[0]
            order = schedules[p][q["case"]][q["role"]]
            cash = (int(gold[p][stem + "-gross"]), int(gold[p][stem + "-proceeds"]))
            assert int(gold[p][stem + "-net"]) == cash[0] - cash[1] > 0
            assert cash[0] - cash[1] not in cash
            for c, v in zip(CONDITIONS, (None, cash), strict=True):
                text = add_ledger(q["question"], v, order)
                shared[p].append(
                    {
                        **q,
                        "id": i + "-" + c,
                        "base_id": i,
                        "condition": c,
                        "question": text,
                        "ids": chat_ids(tok, text),
                    }
                )
            if q["task"] != "net":
                continue
            for a in ARMS:
                files = [
                    PREVIOUS / "raw" / p / a / (stem + "-" + t + ".json")
                    for t in ("gross", "proceeds")
                ]
                raw = [read(f) for f in files]
                pair = [integer(r) for r in raw]
                text = (
                    q["question"]
                    if None in pair
                    else add_ledger(q["question"], pair, order)
                )
                routes[p][a].append(
                    {
                        **q,
                        "id": i + "-self",
                        "base_id": i,
                        "condition": "self",
                        "reported": pair,
                        "upstream_sha256": [sha(f) for f in files],
                        "upstream_steps": sum(r["steps"] for r in raw),
                        "question": text,
                        "ids": chat_ids(tok, text),
                    }
                )
    freeze(ROUTES, routes)
    freeze(
        DESIGN,
        {
            "panels": shared,
            "routes_sha256": sha(ROUTES),
            "wording_design": sha(WORDS),
            "wording_scores": sha(PREVIOUS / "scores.json"),
            "wording_report": sha(PREVIOUS / "report.json"),
            "gold": sha(PREVIOUS / "gold.json"),
            "main_design": sha(MAIN_DESIGN),
            "order": schedules,
            "protocol": "All 16 previously studied training inventories and 24 held-out same-format single-marked inventories, two counterfactual sale scopes each. Five W8 checkpoints, full 24-layer greedy generation up to 2048, original device. Insert two verified dollar totals or neutral bookkeeping clauses before the original final question; alternate clause order within inventory. Gross and resale tasks can read a supplied number directly. Net is never given. Reuse archived original generations. Primary endpoints on seen inventories: change vs reminder in correct net for triple-target checkpoints averaged across two locked orders and two scopes within inventory, and triple-correct counts reported separately. Secondary: all five models, all other endpoints and rewritten inventories. Self route uses the same model's archived unhinted gross/proceeds fully generated answers, only deterministic nonnegative integer extraction, otherwise original question. Independently regenerate final net. Charge both upstream traces, score oracle, direct and self by paired final numerical answers. Never use gold to pick self route; permitted diagnosis only.",
        },
    )


def worker(s, slot):
    cfg = read(DESIGN)
    routes = read(ROUTES)
    assert sha(ROUTES) == cfg["routes_sha256"]
    off = slot % len(ARMS)
    for a in ARMS[off:] + ARMS[:off]:
        get = {p: cfg["panels"][p] + routes[p][a] for p in PANELS}
        generate_arm(
            s,
            a,
            PANELS if slot % 2 else PANELS[::-1],
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=get.__getitem__,
        )


def samples(partial=False):
    from answer_recovery import answer_key
    from writer_kv23 import W8

    cfg = read(DESIGN)
    routes = read(ROUTES)
    tag = sha(DESIGN)
    for a in ARMS:
        folder, name = source(a)
        digest = read(folder / (name + "-train.json"))["checkpoint_sha256"]
        for p in PANELS:
            for q in cfg["panels"][p] + routes[p][a]:
                f = ROOT / "raw" / p / a / (q["id"] + ".json")
                if partial and not f.exists():
                    continue
                r = read(f)
                assert (
                    r["arm"],
                    r["id"],
                    r["depth"],
                    r["site"],
                    r["panel"],
                    tuple(r["sources"]),
                    r["checkpoint_sha256"],
                    r["design_sha256"],
                ) == (a, q["id"], 24, q["site"], p, W8, digest, tag)
                assert (
                    {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                    in r["gpu"]
                    and 0 < r["steps"] <= 2048
                    and (r["eos"] or r["steps"] == 2048)
                )
                yield q, r, answer_key("money-" + p + "-" + q["id"], r["text"])


def score():
    import numpy as np

    from answer_recovery import extract
    from writer_amount_score import evaluate
    from writer_kv23 import RUN
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval
    from writer_self_counts import integer

    if len(list((ROOT / "raw").glob("*/*/*.json"))) != 2800:
        return False
    cfg = read(DESIGN)
    gold = read(PREVIOUS / "gold.json")
    base = read(PREVIOUS / "scores.json")
    qs = read(WORDS)["panels"]
    routes = read(ROUTES)
    assert all(
        cfg[key] == sha(f)
        for key, f in (
            ("routes_sha256", ROUTES),
            ("wording_design", WORDS),
            ("wording_scores", PREVIOUS / "scores.json"),
            ("wording_report", PREVIOUS / "report.json"),
            ("gold", PREVIOUS / "gold.json"),
            ("main_design", MAIN_DESIGN),
        )
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    b = blind_readings()
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    for q, r, k in samples():
        v = b.get(k) or extract(r)
        if v is None:
            return False
        p = r["panel"]
        a = r["arm"]
        i = q["base_id"]
        prior = read(PREVIOUS / "raw" / p / a / (i + ".json"))
        assert all(
            r[h] == prior[h]
            for h in (
                "panel",
                "site",
                "arm",
                "gpu",
                "checkpoint_sha256",
                "depth",
                "sources",
            )
        )
        ans = v["answer"]
        rows[p][a][q["id"]] = {
            "answer": ans,
            "correct": ans is not None and Fraction(ans) == Fraction(gold[p][i]),
            "key": k,
            "evidence": v["evidence"],
            "eos": r["eos"],
            "steps": r["steps"],
        }
    totals = {}
    comparisons = {}
    self_cost = {}
    avg = {}
    replay = {}
    for p in PANELS:
        cases = list(dict.fromkeys(q["case"] for q in qs[p]))
        conditions = ("original", *CONDITIONS, "self")
        totals[p] = {}
        comparisons[p] = {}
        self_cost[p] = {}
        replay[p] = {}
        effects = {}
        for a in ARMS:
            bits = {c: {} for c in conditions}
            cost = 0
            checks = {}
            equal = 0
            identical = 0
            route = {q["base_id"]: q for q in routes[p][a]}
            parents = {q["id"]: q for q in qs[p]}
            verified_q = {
                q["base_id"]: q
                for q in cfg["panels"][p]
                if q["condition"] == "verified-amounts"
            }
            for case in cases:
                for role in ("marked", "other"):
                    pre = case + "-" + role + "-"
                    net = pre + "net"
                    r = route[net]
                    facts = [
                        read(PREVIOUS / "raw" / p / a / (pre + t + ".json"))
                        for t in ("gross", "proceeds")
                    ]
                    vals = [integer(f) for f in facts]
                    assert (
                        vals == r["reported"]
                        and r["upstream_steps"] == sum(f["steps"] for f in facts)
                        and r["upstream_sha256"]
                        == [
                            sha(PREVIOUS / "raw" / p / a / (pre + t + ".json"))
                            for t in ("gross", "proceeds")
                        ]
                    )
                    got = [
                        x is not None and Fraction(x) == Fraction(gold[p][pre + t])
                        for x, t in zip(vals, ("gross", "proceeds"), strict=True)
                    ]
                    expected = (
                        parents[net]["question"]
                        if None in vals
                        else add_ledger(
                            parents[net]["question"], vals, cfg["order"][p][case][role]
                        )
                    )
                    assert r["question"] == expected
                    for key, flag in (
                        ("fallback", None in vals),
                        ("both_amounts_right", all(got)),
                        ("gross_right", got[0]),
                        ("proceeds_right", got[1]),
                    ):
                        checks[key] = checks.get(key, 0) + int(flag)
                    # Compare free generation and arithmetic on the identical pair
                    # of deployment-visible answers. Count fallbacks separately.
                    generated = rows[p][a][net + "-self"]
                    predicted = generated["answer"]
                    if None not in vals:
                        arithmetic = vals[0] - vals[1]
                        sub_correct = arithmetic == Fraction(gold[p][net])
                        gen_correct = generated["correct"]
                        for key, flag in (
                            ("subtraction_matches_gold", sub_correct),
                            (
                                "correct_subtraction_with_an_incorrect_operand",
                                sub_correct and not all(got),
                            ),
                            (
                                "generation_follows_subtraction",
                                predicted is not None
                                and Fraction(predicted) == arithmetic,
                            ),
                            (
                                "correct_by_subtraction_only",
                                sub_correct and not gen_correct,
                            ),
                            (
                                "correct_by_generation_only",
                                gen_correct and not sub_correct,
                            ),
                            (
                                "self_generation_correct_with_both_operands_right",
                                gen_correct and all(got),
                            ),
                        ):
                            checks[key] = checks.get(key, 0) + int(flag)
                    elif generated["correct"]:
                        checks["correct_on_fallback"] = (
                            checks.get("correct_on_fallback", 0) + 1
                        )
                    match = None
                    if r["ids"] == parents[net]["ids"]:
                        match = PREVIOUS / "raw" / p / a / (net + ".json")
                    if r["ids"] == verified_q[net]["ids"]:
                        match = ROOT / "raw" / p / a / (net + "-verified-amounts.json")
                    if match:
                        identical += 1
                        equal += (
                            read(match)["generated_ids_sha256"]
                            == read(ROOT / "raw" / p / a / (net + "-self.json"))[
                                "generated_ids_sha256"
                            ]
                        )
                    for c in conditions:
                        if c == "self":
                            val = rows[p][a][net + "-self"]
                            measures = {"net": val["correct"]}
                            cost += r["upstream_steps"] + val["steps"]
                        else:
                            items = [
                                base[p][a][pre + t]
                                if c == "original"
                                else rows[p][a][pre + t + "-" + c]
                                for t in TASKS
                            ]
                            measures = evaluate(items, gold[p][net])
                        for m, v in measures.items():
                            bits[c].setdefault(m, {}).setdefault(case, []).append(
                                int(v)
                            )
            totals[p][a] = {
                c: {m: sum(sum(z) for z in ss.values()) for m, ss in ds.items()}
                for c, ds in bits.items()
            }
            self_cost[p][a] = {
                **checks,
                "self_total_generated_steps": cost,
                "direct_steps": sum(
                    base[p][a][q["id"]]["steps"] for q in qs[p] if q["task"] == "net"
                ),
            }
            replay[p][a] = {"matching_prompts": identical, "matching_tokens": equal}
            comparisons[p][a] = {}
            for l, h in (
                ("verified-amounts", "reminder"),
                ("verified-amounts", "original"),
                ("reminder", "original"),
                ("self", "original"),
                ("self", "verified-amounts"),
            ):
                comp = {}
                k = l + " vs " + h
                comparisons[p][a][k] = comp
                for m in ("net", "all_three", "gross", "proceeds"):
                    if m not in bits[l] or m not in bits[h]:
                        continue
                    delta = np.array([bits[l][m][case] for case in cases]) - np.array(
                        [bits[h][m][case] for case in cases]
                    )
                    comp[m] = {
                        **interval(delta.mean(axis=1)),
                        "gains": int((delta > 0).sum()),
                        "losses": int((delta < 0).sum()),
                    }
                    effects[a, k, m] = delta.mean(axis=1)
        avg[p] = {
            m: interval(
                np.mean(
                    [
                        effects[a, "verified-amounts vs reminder", m]
                        for a in ("three-a", "three-b")
                    ],
                    axis=0,
                )
            )
            for m in ("net", "all_three")
        }
    pk, keys = verified_packets("cashop*-input.jsonl")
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
            "generations": 2800,
            "archived_direct": 1200,
            "totals": totals,
            "paired": comparisons,
            "three_target_effect": avg,
            "self_route": self_cost,
            "matching_prompt_replay": replay,
            "new_blind_answers": len(keys),
            "blind_packets": pk,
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
            raise SystemExit("Awaiting model answers or blind readings")
    else:
        worker(a.action, a.slot)
