"""Cross the two inventory counts in previously evaluated resale problems."""

import argparse
from fractions import Fraction

from answer_recovery import answer_key, extract
from writer_followup import read, save
from writer_kv23 import RUN, W8
from writer_label_replication import weights
from writer_protection_seeds import generate_arm
from writer_scope_training import ROOT as SCOPE
from writer_task_policy import freeze, sha

ROOT = SCOPE / "count-hints"
DESIGN = ROOT / "design.json"
ARMS = ("W0", "verified")
NEW = ("buy", "sell")


def prepare():
    from transformers import AutoTokenizer

    from writer_placement import MODEL, chat_ids
    from writer_quantity_ledger import DESIGN as LEDGER
    from writer_target_quantity import DESIGN as TX

    old = read(LEDGER)
    indexed = {q["id"]: q for q in old["rows"]}
    facts = read(TX)["transactions"]
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = []
    for q in old["rows"]:
        if q["condition"] != "units" or q["target"] != "net":
            continue
        case = q["transaction"]
        f = facts[case]
        sold = f["per_group"] * f["units"]
        purchased = f["groups"] * sold
        controls = {
            "buy": (
                f"{purchased} items were bought in the original purchase",
                "the original purchase was entered in the records",
            ),
            "sell": (
                f"{sold} items were sold in the later sale",
                "the later sale was entered in the records",
            ),
        }
        assert 0 < sold < purchased
        neither = q["question"]
        for counted, plain in controls.values():
            assert neither.count(counted) == 1
            neither = neither.replace(counted, plain)
        neutral = indexed[case + "-net-neutral"]
        assert neither == neutral["question"] and q["site"] == neutral["site"]
        for keep, drop in (("buy", "sell"), ("sell", "buy")):
            question = q["question"].replace(*controls[drop])
            rows.append(
                {
                    "id": case + "-net-" + keep,
                    "transaction": case,
                    "condition": keep,
                    "site": q["site"],
                    "sale_first": q["sale_first"],
                    "question": question,
                    "ids": chat_ids(tok, question),
                }
            )
    assert len({r["question"] for r in rows}) == len(rows) == 48
    freeze(
        DESIGN,
        {
            "rows": rows,
            "scope_report": sha(SCOPE / "report.json"),
            "ledger_design": sha(LEDGER),
            "ledger_scores": sha(LEDGER.parent / "scores.json"),
            "transactions": sha(TX),
            "protocol": "Post hoc diagnosis of 24 previous development transactions, all explicitly asking for net outlay. Use the same device, greedy 2048-token generation, and 24 layers as the prior ledger run. Start from its exact two-count paragraph. Replace exactly one factual clause with the corresponding clause of the original reminder. Reuse both endpoint evaluations; compare bought only, sold only, both counts and neither by paired final numerical correctness. No training or official test; native is a second architecture on the same problems.",
        },
    )


def worker(site, slot):
    rows = read(DESIGN)["rows"]
    arms = ARMS[::-1] if slot % 2 else ARMS
    for a in arms:
        generate_arm(
            site,
            a,
            ("net",),
            ROOT,
            sha(DESIGN),
            None if a == "W0" else weights(a),
            get_questions=lambda _: rows,
        )


def samples(partial=False):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    warm, n = weights("verified")
    digest = read(warm / (n + "-train.json"))["checkpoint_sha256"]
    for q in cfg["rows"]:
        for a in ARMS:
            path = ROOT / "raw/net" / a / (q["id"] + ".json")
            if partial and not path.exists():
                continue
            r = read(path)
            assert (
                r["id"],
                r["arm"],
                r["depth"],
                r["site"],
                r["design_sha256"],
                tuple(r["sources"]),
                r["checkpoint_sha256"],
            ) == (
                q["id"],
                a,
                24,
                q["site"],
                tag,
                () if a == "W0" else W8,
                None if a == "W0" else digest,
            )
            assert (
                {"diamond": "MI250", "local": "4090", "x570": "9700"}[q["site"]]
                in r["gpu"]
                and 0 < r["steps"] <= 2048
                and (r["steps"] == 2048 or r["eos"])
            )
            yield q, r, answer_key("countfactor-" + q["id"], r["text"])


def score():
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_quantity_ledger import DESIGN as LEDGER
    from writer_target_quantity import DESIGN as TX

    cfg = read(DESIGN)
    ledger = read(LEDGER.parent / "scores.json")
    facts = read(TX)["transactions"]
    assert (
        cfg["scope_report"] == sha(SCOPE / "report.json")
        and cfg["transactions"] == sha(TX)
        and cfg["ledger_scores"] == sha(LEDGER.parent / "scores.json")
        and cfg["ledger_design"] == sha(LEDGER)
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    if len(list((ROOT / "raw/net").glob("*/*.json"))) != 96:
        return False
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        a = r["arm"]
        case = q["transaction"]
        gold = facts[case]["net"][0]
        val = v["answer"]
        rows[a].setdefault(case, {})[q["condition"]] = {
            "answer": val,
            "evidence": v["evidence"],
            "key": k,
            "correct": val is not None and Fraction(val) == gold,
        }
    comparisons = (
        ("buy", "neutral"),
        ("sell", "neutral"),
        ("units", "buy"),
        ("units", "sell"),
        ("sell", "buy"),
        ("units", "neutral"),
    )
    totals = {}
    paired = {}
    interaction = {}
    both_needed = {}
    signed_change = {}
    lower_questions = {
        q["transaction"] for q in cfg["rows"] if "cash balance lower" in q["question"]
    }
    assert len(lower_questions) == 12
    for a, cases in rows.items():
        assert len(cases) == 24
        for case, conditions in cases.items():
            assert set(conditions) == set(NEW)
            new = read(ROOT / "raw/net" / a / (case + "-net-buy.json"))
            for c in ("neutral", "units"):
                old_id = case + "-net-" + c
                v = ledger[a][old_id]
                old = read(LEDGER.parent / "raw/ledger" / a / (old_id + ".json"))
                assert all(
                    old[k] == new[k]
                    for k in (
                        "gpu",
                        "arm",
                        "site",
                        "depth",
                        "sources",
                        "checkpoint_sha256",
                    )
                )
                assert old["design_sha256"] == cfg["ledger_design"]
                assert answer_key("tqledger-" + old_id, old["text"]) == v["key"]
                correct = (
                    v["answer"] is not None
                    and Fraction(v["answer"]) == facts[case]["net"][0]
                )
                assert correct == v["correct"]
                conditions[c] = v
        good = {
            c: {case for case, d in cases.items() if d[c]["correct"]}
            for c in ("neutral", "buy", "sell", "units")
        }
        totals[a] = {c: len(x) for c, x in good.items()}
        signed_change[a] = {}
        for c, correct_cases in good.items():
            negative = {
                case
                for case in lower_questions
                if cases[case][c]["answer"] is not None
                and Fraction(cases[case][c]["answer"]) == -facts[case]["net"][0]
            }
            signed_change[a][c] = {
                "correct_including_signed_cash_changes": len(correct_cases | negative),
                "added_cases": sorted(negative),
            }
        both_needed[a] = sorted(
            good["units"] - good["sell"] - good["buy"] - good["neutral"]
        )
        paired[a] = {
            x + " vs " + y: {
                "gains": sorted(good[x] - good[y]),
                "losses": sorted(good[y] - good[x]),
            }
            for x, y in comparisons
        }
        interaction[a] = (
            len(good["units"])
            - len(good["buy"])
            - len(good["sell"])
            + len(good["neutral"])
        ) / 24
    packets, keys = verified_packets("countfactor*-input.jsonl")
    assert keys.issubset(
        {v[c]["key"] for cases in rows.values() for v in cases.values() for c in NEW}
    )
    save(ROOT / "scores.json", rows)
    main_design = read(SCOPE / "design.json")
    main_gold = read(SCOPE / "gold.json")["binding"]
    main_scores = read(SCOPE / "scores.json")["binding"]
    change_ids = [
        q["id"]
        for q in main_design["panels"]["binding"]
        if q["task"] == "net" and "cash decreased" in q["question"]
    ]
    assert len(change_ids) == 48
    main_negative = {
        a: [
            i
            for i in change_ids
            if results[i]["answer"] is not None
            and Fraction(results[i]["answer"]) == -Fraction(main_gold[i])
        ]
        for a, results in main_scores.items()
    }
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "totals": totals,
            "paired": paired,
            "descriptive_interaction": interaction,
            "correct_only_with_both_counts": both_needed,
            "posthoc_signed_change_on_balance_lower_wording": signed_change,
            "additional_signed_matches_on_main_cash_decreased_wording": main_negative,
            "new_generations": 96,
            "archived_control_generations": 96,
            "new_blind_answers": len(keys),
            "new_blind_packets": packets,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "score", "local", "diamond", "x570"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare()
    elif a.mode == "score":
        if not score():
            raise SystemExit("Awaiting raw answers or blind readings")
    else:
        worker(a.mode, a.slot)
