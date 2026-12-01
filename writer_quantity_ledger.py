"""Supply verified inventory counts or cash amounts on the same explicit outlay questions."""

import argparse
from collections import Counter
from fractions import Fraction

from transformers import AutoTokenizer

from answer_recovery import answer_key
from writer_action_study import OLD
from writer_followup import read, save
from writer_kv23 import RUN, W8
from writer_label_replication import weights
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_target_quantity import DESIGN as PROBE
from writer_target_quantity import ROOT as MAIN
from writer_task_policy import freeze, sha

ROOT = MAIN / "ledger"
DESIGN = ROOT / "design.json"
ARMS = (
    "W0",
    "W8",
    "uniform",
    "verified",
    *[
        f"new-{arm}-{order}"
        for order in ("original", "a", "b")
        for arm in ("repair", "protected", "matched")
    ],
)
CONDITIONS = ("neutral", "units", "cash")


def weight_source(a):
    if a in ("W0", "W8"):
        return None
    return (OLD, "uniform") if a == "uniform" else weights(a)


def prepare():
    old = read(PROBE)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = []
    for q in old["rows"]:
        k = q["transaction"]
        target = q["target"]
        fact = old["transactions"][k]
        if fact["panel"] != "transfer" or target not in ("gross", "net"):
            continue
        tag = q["id"]
        stem = fact["stem"]
        assert q["question"].startswith(stem + " ")
        tail = q["question"][len(stem) :]
        sold = fact["per_group"] * fact["units"]
        entries = {
            "neutral": (
                "the original purchase was entered in the records",
                "the later sale was entered in the records",
            ),
            "units": (
                f"{fact['groups'] * sold} items were bought in the original purchase",
                f"{sold} items were sold in the later sale",
            ),
            "cash": (
                f"the original purchase payment was ${fact['gross']}",
                f"the later sale brought in ${fact['proceeds'][0]}",
            ),
        }
        for condition, parts in entries.items():
            # Within every theme and wording, alternate the order of the two recorded facts.
            reverse = int(k.split("-")[-1]) // 2
            line = (
                " The transaction record confirms that "
                + " and that ".join(parts[::-1] if reverse else parts)
                + "."
            )
            question = stem + line + tail
            rows.append(
                {
                    "id": tag + "-" + condition,
                    "transaction": k,
                    "condition": condition,
                    "target": target,
                    "site": q["site"],
                    "question": question,
                    "ids": chat_ids(tok, question),
                    "sale_first": bool(reverse),
                }
            )
    assert len({q["question"] for q in rows}) == len(rows) == 144
    freeze(
        DESIGN,
        {
            "previous_report": sha(MAIN / "report.json"),
            "probe_sha256": sha(PROBE),
            "arms": list(ARMS),
            "rows": rows,
            "analysis": "Exploratory intervention designed after the first controlled probe. Keep the 24 transactions, hardware and two target questions. Compare a bookkeeping reminder, exact purchased/sold counts, and exact payment/receipts. Cash never states net outlay. Alternate the order of the two facts within each theme and wording. Score joint correctness and net alone, paired gains/losses vs the reminder for both informative conditions, along with the original no-hint answers. Evaluate native, raw W8, uniform, warm, and all nine newly trained models. The arms change information and wording together; no claim of a unique mechanism.",
        },
    )


def worker(site, slot):
    cfg = read(DESIGN)
    n = slot % len(ARMS)
    for a in ARMS[n:] + ARMS[:n]:
        generate_arm(
            site,
            a,
            ("ledger",),
            ROOT,
            sha(DESIGN),
            weight_source(a),
            get_questions=lambda _: cfg["rows"],
        )


def samples(partial=False):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    digest = {}
    for a in ARMS:
        source = weight_source(a)
        digest[a] = (
            None
            if source is None
            else read(source[0] / (source[1] + "-train.json"))["checkpoint_sha256"]
        )
    for q in cfg["rows"]:
        for a in ARMS:
            f = ROOT / "raw/ledger" / a / (q["id"] + ".json")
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
                "ledger",
                24,
                () if a == "W0" else W8,
                tag,
                digest[a],
            )
            assert (
                {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                in r["gpu"]
                and 0 < r["steps"] <= 2048
                and (r["eos"] or r["steps"] == 2048)
            )
            yield q, r, answer_key("tqledger-" + q["id"], r["text"])


def score():
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_quantity_history import ROOT as HISTORY
    from writer_target_quantity_score import category

    cfg = read(DESIGN)
    old = read(PROBE)
    assert (
        cfg["previous_report"] == sha(MAIN / "report.json")
        and cfg["probe_sha256"] == sha(PROBE)
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    if (
        len(list((ROOT / "raw/ledger").glob("*/*.json"))) != 1872
        or not (HISTORY / "scores.json").exists()
    ):
        return False
    no_hints = {
        **read(MAIN / "scores.json"),
        **read(HISTORY / "scores.json")["contrast"],
    }
    sale_scope = {}
    self_computed_net = {}
    for a in ARMS:
        counts = Counter()
        ledger_right = set()
        direct_right = set()
        incomplete = 0
        canceling_errors = 0
        for k, f in old["transactions"].items():
            if f["panel"] != "transfer":
                continue
            answer = no_hints[a][k + "-proceeds"]["answer"]
            amount = Fraction(answer) if answer is not None else None
            purchase = no_hints[a][k + "-gross"]["answer"]
            if no_hints[a][k + "-net"]["category"] == "net":
                direct_right.add(k)
            if purchase is None or amount is None:
                incomplete += 1
            elif Fraction(purchase) - amount == f["net"][0]:
                ledger_right.add(k)
                canceling_errors += Fraction(purchase) != f["gross"]
            one = f["proceeds"][0]
            alternatives = {
                one: "canceled_group",
                one * (f["groups"] - 1): "remaining_groups",
                one * f["groups"]: "all_groups",
            }
            assert len(alternatives) == 3
            counts[
                alternatives.get(amount, "unresolved" if amount is None else "other")
            ] += 1
        sale_scope[a] = dict(counts)
        self_computed_net[a] = {
            "correct": len(ledger_right),
            "direct_correct": len(direct_right),
            "missing_numeric_input": incomplete,
            "correct_with_canceling_input_errors": canceling_errors,
            "gains_vs_direct": sorted(ledger_right - direct_right),
            "losses_vs_direct": sorted(direct_right - ledger_right),
        }
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    for q, r, key in samples():
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        f = old["transactions"][q["transaction"]]
        cat = category(f, v["answer"])
        rows[r["arm"]][q["id"]] = {
            "key": key,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "category": cat,
            "correct": cat == q["target"],
            "eos": r["eos"],
        }
    keys = [k for k, v in old["transactions"].items() if v["panel"] == "transfer"]
    metrics = {}
    pair_effect = {}
    for a in ARMS:
        d = rows[a]
        assert len(d) == 144
        metrics[a] = {}
        pair_effect[a] = {}
        correct = {}
        for condition in ("no_hint", *CONDITIONS):
            good = {}
            for t in ("gross", "net"):
                good[t] = {
                    k
                    for k in keys
                    if (
                        no_hints[a][k + "-" + t]
                        if condition == "no_hint"
                        else d[k + "-" + t + "-" + condition]
                    )["category"]
                    == t
                }
            good["both"] = good["gross"] & good["net"]
            correct[condition] = good
            metrics[a][condition] = {t: len(x) for t, x in good.items()}
        for c in ("units", "cash"):
            pair_effect[a][c] = {
                t: {
                    "gained": sorted(correct[c][t] - correct["neutral"][t]),
                    "lost": sorted(correct["neutral"][t] - correct[c][t]),
                }
                for t in ("gross", "net", "both")
            }
    packets, read_keys = verified_packets("tqledger*-input.jsonl")
    assert read_keys == {
        v["key"] for d in rows.values() for v in d.values() if v["key"] in blind
    }
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "main_scores": sha(MAIN / "scores.json"),
            "history_scores": sha(HISTORY / "scores.json"),
            "generations": 1872,
            "metrics": metrics,
            "vs_neutral": pair_effect,
            "original_proceeds_number_matches": sale_scope,
            "offline_net_from_two_model_answers": self_computed_net,
            "blind_packets": packets,
            "blind_answers": len(read_keys),
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570", "score"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "score":
        if not score():
            raise SystemExit("Waiting for generation or blind readings")
    else:
        worker(args.action, args.slot)
