"""Score actual free answers to separate purchase, resale and net-outlay questions."""

from collections import Counter
from fractions import Fraction

import numpy as np

from answer_recovery import extract
from writer_amount_training import (
    ARMS,
    DESIGN,
    LEARNED,
    ORDERS,
    PANELS,
    PLAN,
    PRIOR,
    REGIMES,
    ROOT,
    TASKS,
    source,
)
from writer_followup import read, save
from writer_kv23 import RUN
from writer_kv23_score import blind_readings
from writer_label_score import final_clock
from writer_protection_score import verified_packets
from writer_scope_score import generation_samples, interval
from writer_task_policy import sha

RAW = ROOT / "raw"
PREFIX = {
    "transactions": "amountcase-",
    "stories": "tqcontrast-",
    "svamp": "svamp-",
    "gsm": "qwen-retention-train-",
}


def samples(partial=False):
    yield from generation_samples(DESIGN, RAW, ARMS, source, PREFIX, partial)


def evaluate(amounts, gold):
    values = [
        Fraction(d["answer"]) if d["answer"] is not None else None for d in amounts
    ]
    purchase, sale, net = values
    recomposed = (
        purchase is not None and sale is not None and purchase - sale == Fraction(gold)
    )
    consistent = None not in values and purchase - sale == net
    all_correct = all(x["correct"] for x in amounts)
    return {
        **{k: x["correct"] for k, x in zip(TASKS, amounts, strict=True)},
        "all_three": all_correct,
        "consistent": consistent,
        "consistent_wrong": consistent and not all_correct,
        "recomposed_net": recomposed,
        "recomposed_with_wrong_operands": recomposed
        and not all(r["correct"] for r in amounts[:2]),
        "only_recomposed_net": recomposed and not amounts[-1]["correct"],
        "only_direct_net": not recomposed and amounts[-1]["correct"],
    }


def summarize(cfg, rows, gold):
    grouped = {}
    summaries = {}
    roles = ("marked", "other")
    lower_by = {
        q["transaction"]
        for q in cfg["panels"]["stories"]
        if q["target"] == "net" and "cash balance lower" in q["question"]
    }
    for a in ARMS:
        store = {}
        groups = {}
        summaries[a] = store
        grouped[a] = groups
        for panel in ("transactions", "stories"):
            family = {}
            if panel == "transactions":
                for case in cfg["cases"]:
                    if case.startswith("dev"):
                        family[case] = [case + "-" + role for role in roles]
            else:
                family = {
                    q["transaction"]: [q["transaction"]] for q in cfg["panels"][panel]
                }
            metrics = {}
            groups[panel] = metrics
            categories = {task: Counter() for task in TASKS}
            store.setdefault("which_final_amount", {})[panel] = categories
            for case, variants in family.items():
                for v in variants:
                    amounts = [rows[panel][a][v + "-" + k] for k in TASKS]
                    outcome = evaluate(amounts, gold[panel][v + "-net"])
                    if panel == "stories":
                        signed = (
                            v in lower_by
                            and amounts[2]["answer"] is not None
                            and Fraction(amounts[2]["answer"])
                            == -Fraction(gold[panel][v + "-net"])
                        )
                        outcome["net_accept_signed_change"] = outcome["net"] or signed
                        outcome["all_three_accept_signed_change"] = (
                            outcome["gross"]
                            and outcome["proceeds"]
                            and (outcome["net"] or signed)
                        )
                    targets = {Fraction(gold[panel][v + "-" + k]): k for k in TASKS}
                    assert len(targets) == 3
                    for task, r in zip(TASKS, amounts, strict=True):
                        label = (
                            "unresolved"
                            if r["answer"] is None
                            else targets.get(Fraction(r["answer"]), "other_value")
                        )
                        categories[task][label] += 1
                    for m, yes in outcome.items():
                        metrics.setdefault(m, {}).setdefault(case, []).append(int(yes))
                if panel == "transactions":
                    for metric, tag in (("all_three", "all_six"), ("net", "both_net")):
                        metrics.setdefault(tag, {})[case] = [
                            int(all(metrics[metric][case]))
                        ]
            store[panel] = {
                m: sum(sum(x) for x in per_case.values())
                for m, per_case in metrics.items()
            }
            if panel == "transactions":
                store["scope_strata"] = {
                    label: {
                        m: sum(
                            sum(x)
                            for k, x in per_case.items()
                            if cfg["cases"][k]["multi"] == multi
                        )
                        for m, per_case in metrics.items()
                    }
                    for multi, label in ((False, "single"), (True, "multiple"))
                }
        for p in ("svamp", "gsm"):
            groups[p] = {
                "correct": {i: [int(r["correct"])] for i, r in rows[p][a].items()}
            }
            store[p] = sum(v[0] for v in groups[p]["correct"].values())
        store["truncated"] = {
            p: sum(not r["eos"] for r in rows[p][a].values()) for p in PANELS
        }
        store["unresolved"] = {
            p: sum(r["answer"] is None for r in rows[p][a].values()) for p in PANELS
        }
        store["output_steps"] = {
            p: sum(r["steps"] for r in rows[p][a].values()) for p in PANELS
        }
    paired = {}
    retained = {}
    for p, metrics in grouped["verified"].items():
        paired[p] = {}
        for m, r in metrics.items():
            paired[p][m] = {}
            bits = {a: np.array([grouped[a][p][m][i] for i in r], int) for a in ARMS}
            if m in {"correct", "all_three"}:
                retained[p] = {}
                for native, warm in ((1, 1), (1, 0), (0, 1), (0, 0)):
                    mask = (bits["W0"] == native) & (bits["verified"] == warm)
                    retained[p][f"native{native}_warm{warm}"] = {
                        "total": int(mask.sum()),
                        "correct": {a: int(bits[a][mask].sum()) for a in LEARNED},
                    }
            for left, right in (
                ("three", "net"),
                ("three", "verified"),
                ("net", "verified"),
            ):
                by_order = {}
                deltas = []
                for o in ORDERS:
                    v = (
                        bits[left + "-" + o]
                        - bits[right if right == "verified" else right + "-" + o]
                    )
                    by_order[o] = {
                        "gains": int((v > 0).sum()),
                        "losses": int((v < 0).sum()),
                    }
                    deltas.append(v.mean(axis=1))
                paired[p][m][f"{left} vs {right}"] = {
                    **interval(np.mean(deltas, axis=0)),
                    "orders": by_order,
                }
    special = {
        i: {a: rows["gsm"][a][i]["answer"] for a in ARMS}
        for i in ("3909", "3426", "6043")
        if i in gold["gsm"]
    }
    return {
        "counts": summaries,
        "paired": paired,
        "previous_regressions": special,
        "correct_by_baseline_status": retained,
    }


def audit(cfg, rows, gold):
    import ast

    from transformers import AutoTokenizer

    from writer_action_study import OLD
    from writer_placement import MODEL, chat_ids
    from writer_protection_transfer import SOURCE, SPEC, number, template
    from writer_target_quantity import ROOT as TX

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    assert (
        sha(PLAN) == cfg["plan_sha256"]
        and sha(ROOT / "gold.json") == cfg["gold_sha256"]
        and sha(PRIOR / "count-hints/report.json") == cfg["parent_report"]
        and sha(PRIOR / "design.json") == cfg["scope_design"]
        and sha(SOURCE) == cfg["source_sha256"]
    )
    assert read(RUN / "component-gate.json")["open_test"] is False
    for p, n in (("transactions", 288), ("stories", 72), ("svamp", 192), ("gsm", 128)):
        qs = cfg["panels"][p]
        assert len(qs) == n == len(gold[p]) and all(
            set(d) == set(gold[p]) for d in rows[p].values()
        )
        assert all(chat_ids(tok, q["question"]) == q["ids"] for q in qs)
    cases = cfg["cases"]
    previous = read(PRIOR / "design.json")
    old_numbers = {tuple(v["numbers"]) for v in previous["cases"].values()}
    old_tx = read(TX / "design.json")["transactions"]
    old_numbers.update(
        (v["groups"], v["per_group"], v["units"], v["price"], v["sale"])
        for v in old_tx.values()
        if v["panel"] == "transfer"
    )
    assert (
        len(cases) == 112
        and len({tuple(v["numbers"]) for v in cases.values()}) == 112
        and not {tuple(v["numbers"]) for v in cases.values()} & old_numbers
    )
    dev = {k: v for k, v in cases.items() if k.startswith("dev")}
    assert len(dev) == 48
    assert set(Counter((v["multi"], v["form"]) for v in dev.values()).values()) == {6}

    def facts(case, role):
        g, c, u, p, s = cases[case]["numbers"]
        h = cases[case]["marked"] if role == "marked" else g - cases[case]["marked"]
        return {
            "gross": g * c * u * p,
            "proceeds": h * c * u * s,
            "net": c * u * (g * p - h * s),
        }

    for k in dev:
        qs = [q for q in cfg["panels"]["transactions"] if q["case"] == k]
        assert len(qs) == 6 and len({q["site"] for q in qs}) == 1
        for q in qs:
            assert int(gold["transactions"][q["id"]]) == facts(k, q["role"])[q["task"]]
    for q in cfg["panels"]["stories"]:
        f = old_tx[q["transaction"]]
        gross = f["groups"] * f["per_group"] * f["units"] * f["price"]
        sale = f["per_group"] * f["units"] * f["sale"]
        assert (
            int(gold["stories"][q["id"]])
            == {"gross": gross, "proceeds": sale, "net": gross - sale}[q["target"]]
        )
    originals = {r["ID"]: r for r in read(SOURCE)}
    earlier_ids = {
        q["id"] for q in read(SPEC)["questions"] + previous["panels"]["svamp"]
    }
    used = {template(originals[k]["Body"]) for k in earlier_ids}
    fresh = []
    for q in cfg["panels"]["svamp"]:
        r = originals[q["id"]]
        fresh.append(template(r["Body"]))
        assert q["question"] == r["Body"].strip() + " " + r[
            "Question"
        ].strip() and number(
            ast.parse(r["Equation"].strip(), mode="eval").body
        ) == Fraction(gold["svamp"][q["id"]]) == Fraction(str(r["Answer"]))
    assert len(set(fresh)) == len(fresh) and not set(fresh) & used
    p = read(PLAN)
    assert sha(OLD / "train.json") == p["archive_sha256"]
    assert (
        Counter(map(tuple, p["orders"]["a"])) == Counter(map(tuple, p["orders"]["b"]))
        and p["orders"]["a"] != p["orders"]["b"]
    )
    for o in ORDERS:
        for j in (0, 576):
            assert sorted(
                idx for t, idx in p["orders"][o][j : j + 576] if t == "target"
            ) == list(range(384))
    for r in p["rows"]:
        derivations = []
        for method in REGIMES:
            ex = r[method]
            answer = facts(r["case"], r["role"])[
                r["slot"] if method == "three" else "net"
            ]
            ids = ex["ids"]
            first = ex["first"]
            final = ex["final_len"]
            pos = ex["positions"]
            assert (
                ex["answer"] == answer
                and tok.decode(ids[-final:-1]) == "#### " + str(answer)
                and ids[-1] == tok.eos_token_id
            )
            assert (
                len(pos) == len(set(pos)) == 32
                and min(pos) >= first
                and pos[-final:] == list(range(len(ids) - final - 1, len(ids) - 1))
            )
            derivations.append(ids[first + 1 : -final])
        assert derivations[0] == derivations[1]
        if r["slot"] == "net":
            assert r["three"] == r["net"]
    checks = {}
    for a in LEARNED:
        m = read(ROOT / (a + "-train.json"))
        c = m["counts"]
        assert (
            m["checkpoint_sha256"] == sha(ROOT / (a + ".safetensors"))
            and m["plan_sha256"] == sha(PLAN)
            and m["design_sha256"] == sha(DESIGN)
            and m["warm_sha256"] == cfg["warm"]
        )
        assert (
            m["steps"] == 1152
            and c["kl_positions"] == 32 * 1152
            and c["answer_ce_positions"] == 32 * 768
            and sum(m["scope"].values()) == 19005440
            and m["initial_logits_exact"]
            and m["installed_final_logits_exact"]
        )
        checks[a] = {
            k: m[k] for k in ("checkpoint_sha256", "steps", "counts", "gpu_seconds")
        }
    for regime in REGIMES:
        assert checks[regime + "-a"]["counts"] == checks[regime + "-b"]["counts"]
    replay = {}
    for p, folder in (
        ("stories", TX / "raw/contrast"),
        ("gsm", PRIOR / "raw/gsm-repeat"),
    ):
        replay[p] = {}
        for a in ARMS[:2]:
            exact = 0
            for q in cfg["panels"][p]:
                f = str(q["id"]) + ".json"
                now = read(RAW / p / a / f)
                prev = read(folder / a / f)
                assert (now["gpu"], now["checkpoint_sha256"]) == (
                    prev["gpu"],
                    prev["checkpoint_sha256"],
                )
                exact += now["generated_ids_sha256"] == prev["generated_ids_sha256"]
            replay[p][a] = exact
    return checks, replay


def score():
    if len(list(RAW.glob("*/*/*.json"))) != 4080:
        return False
    cfg = read(DESIGN)
    gold = read(ROOT / "gold.json")
    blind = blind_readings()
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        p = r["panel"]
        i = str(q["id"])
        answer = final_clock(q["question"], r["text"]) or v["answer"]
        rows[p][r["arm"]][i] = {
            "key": k,
            "answer": answer,
            "evidence": v["evidence"],
            "correct": answer is not None and Fraction(answer) == Fraction(gold[p][i]),
            "eos": r["eos"],
            "steps": r["steps"],
        }
    checks, replay = audit(cfg, rows, gold)
    summ = summarize(cfg, rows, gold)
    packets, keys = verified_packets("amounts*-input.jsonl")
    assert keys.issubset(
        {
            v["key"]
            for ds in rows.values()
            for d in ds.values()
            for v in d.values()
            if v["key"] in blind
        }
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "generations": 4080,
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "training": checks,
            "baseline_replay": replay,
            **summ,
            "new_blind_answers": len(keys),
            "new_blind_packets": packets,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__" and not score():
    raise SystemExit("Awaiting model answers or blind readings")
