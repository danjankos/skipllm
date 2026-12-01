"""Audit matched Writer training and paired final numerical answers on unseen quantities."""

from collections import Counter
from fractions import Fraction

import numpy as np

from answer_recovery import extract
from writer_equation_training import (
    AMOUNT,
    AMOUNT_DESIGN,
    BASE,
    BASE_PANELS,
    DESIGN,
    GOLD,
    GRID,
    GRID_DESIGN,
    KINDS,
    LEARNED,
    OLD,
    PLAN,
    ROOT,
    SOURCE,
    TRAINED_PANELS,
    layout,
    source,
)
from writer_followup import LAYOUTS, read, save
from writer_kv23 import RUN
from writer_kv23_score import blind_readings
from writer_protection_score import verified_packets
from writer_scope_score import generation_samples, interval
from writer_task_policy import sha

PREFIX = {
    "direct": "eq51-",
    "transfer": "eq51-",
    "hints": "eq51-",
    "grid": "svgrid-",
    "gsm": "qwen-retention-train-",
}
TOTAL = 4688


def samples(partial=False):
    for arms, panels in ((BASE, BASE_PANELS), (LEARNED, TRAINED_PANELS)):
        yield from generation_samples(
            DESIGN,
            ROOT / "raw",
            arms,
            source,
            PREFIX,
            partial,
            layouts={a: LAYOUTS[layout(a)] for a in arms},
            panels=panels,
        )


def stratified(delta):
    d = np.asarray(delta, dtype=float).reshape(3, 24)
    rng = np.random.default_rng(27113053)
    ordered = np.arange(3)[None, :, None]
    means = np.concatenate(
        [
            d[ordered, rng.integers(0, 24, size=(1000, 3, 24))].mean((1, 2))
            for _ in range(20)
        ]
    )
    return {
        "delta": float(d.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "cases": int(d.size),
        "templates": 3,
    }


def audit(cfg, plan):
    import ast

    from transformers import AutoTokenizer

    from writer_equation_training import terms, trajectory
    from writer_placement import MODEL, chat_ids
    from writer_protection_transfer import number

    assert all(
        cfg[k] == sha(p)
        for k, p in (
            ("plan_sha256", PLAN),
            ("gold_sha256", GOLD),
            ("grid_scores", GRID / "scores.json"),
            ("grid_design", GRID_DESIGN),
            ("grid_report", GRID / "report.json"),
            ("amount_scores", AMOUNT / "scores.json"),
            ("amount_design", AMOUNT_DESIGN),
            ("svamp_sha256", SOURCE),
        )
    )
    assert (
        plan["archive_sha256"] == sha(OLD / "train.json")
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    gold = read(GOLD)
    inputs = set()
    splits = {}
    for p, qs in cfg["panels"].items():
        ids = {q["id"] for q in qs}
        assert len(ids) == len(qs) and set(gold[p]) == {str(k) for k in ids}
        for q in qs:
            assert q["ids"] == chat_ids(tok, q["question"])
            if p not in ("direct", "hints", "transfer"):
                continue
            assert number(ast.parse(q["equation"], mode="eval").body) == Fraction(
                gold[p][q["id"]]
            )
            if q["form"] == "direct":
                assert q["question"] not in inputs
                inputs.add(q["question"])
        if p in ("direct", "transfer"):
            splits[p] = {tuple(q["numbers"]) for q in qs}
            assert len(splits[p]) == 72
    training = plan["rows"]
    splits["train"] = {tuple(q["numbers"]) for q in training}
    assert len(splits["train"]) == 144 and sum(map(len, splits.values())) == len(
        set.union(*splits.values())
    )
    for r in training:
        t = trajectory(
            tok, r["question"], terms(r["kind"], r["numbers"], r["alternate"])
        )
        assert all(t[k] == r[k] for k in t) and r["question"] not in inputs
    expected = Counter(map(tuple, plan["orders"]["a"]))
    assert (
        expected == Counter(map(tuple, plan["orders"]["b"]))
        and plan["orders"]["a"] != plan["orders"]["b"]
    )
    counts = {}
    for a in LEARNED:
        m = read(ROOT / (a + "-train.json"))
        reg, order = a.split("-")
        positions = sum(
            len(training[i][reg]) + len(training[i]["final"])
            for t, i in plan["orders"][order]
            if t == "target"
        )
        assert (
            m["counts"]["answer_ce_positions"] == positions
            and m["counts"]["kl_positions"] == 864 * 32
            and m["steps"] == 864
        )
        assert (
            m["initial_logits_exact"]
            and m["installed_final_logits_exact"]
            and sum(m["scope"].values()) == 19005440
        )
        assert (
            m["design_sha256"] == sha(DESIGN)
            and m["plan_sha256"] == sha(PLAN)
            and m["warm_sha256"] == cfg["warm"]
            and m["checkpoint_sha256"] == sha(ROOT / (a + ".safetensors"))
        )
        counts[a] = {
            **m["counts"],
            "seconds": m["gpu_seconds"],
            "weights": sum(m["scope"].values()),
            "steps": m["steps"],
        }
    assert (
        len(
            {
                (d["answer_ce_positions"], d["kl_positions"], d["input_tokens"])
                for d in counts.values()
            }
        )
        == 1
    )
    return counts


def delta_stats(d, *, is_stratified=True):
    d = np.asarray(d, dtype=int)
    return {
        **(stratified(d) if is_stratified else interval(d)),
        "gains": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def score():
    if len(list((ROOT / "raw").glob("*/*/*.json"))) != TOTAL:
        return False
    cfg = read(DESIGN)
    plan = read(PLAN)
    gold = read(GOLD)
    blind = blind_readings()
    used = set()
    rows = {p: {} for p in cfg["panels"]}
    for q, r, k in samples():
        result = blind.get(k) or extract(r)
        if result is None:
            return False
        if k in blind:
            used.add(k)
        a = r["arm"]
        p = r["panel"]
        i = str(q["id"])
        ans = result["answer"]
        rows[p].setdefault(a, {})[i] = {
            "answer": ans,
            "correct": ans is not None and Fraction(ans) == Fraction(gold[p][i]),
            "key": k,
            "evidence": result["evidence"],
            "eos": r["eos"],
            "steps": r["steps"],
        }
    counts = audit(cfg, plan)
    # The two historical retention panels use identical text, device assignment,
    # maximum length and warm checkpoint. Verify their raw provenance.
    for p, ref, design, oldp in (
        ("grid", GRID, GRID_DESIGN, "grid"),
        ("gsm", AMOUNT, AMOUNT_DESIGN, "gsm"),
    ):
        oldrows = read(ref / "scores.json")
        oldrows = oldrows if p == "grid" else oldrows[oldp]
        oldqs = {str(q["id"]): q for q in read(design)["panels"][oldp]}
        for a in ("verified", "W0"):
            rows[p][a] = {}
            for q in cfg["panels"][p]:
                i = str(q["id"])
                old = oldqs[i]
                assert all(q[k] == old[k] for k in ("id", "site", "ids", "question"))
                r = read(ref / "raw" / oldp / a / (i + ".json"))
                assert (
                    r["site"] == q["site"]
                    and r["depth"] == 24
                    and tuple(r["sources"]) == LAYOUTS[layout(a)]
                    and r["checkpoint_sha256"]
                    == (cfg["warm"] if a == "verified" else None)
                )
                v = oldrows[a][i]
                assert v["correct"] == (
                    v["answer"] is not None
                    and Fraction(v["answer"]) == Fraction(gold[p][i])
                )
                rows[p][a][i] = v
    diag = {}
    summ = {}
    pair = {}
    retained = {}
    answer_switch = {}
    for p in ("direct", "transfer"):
        qs = cfg["panels"][p]
        ds = {}
        for a, rs in rows[p].items():
            x = np.array(
                [
                    [
                        [
                            int(rs[f"{p}-{kind}-{j:02}-{ask}-direct"]["correct"])
                            for ask in ("trigger", "other")
                        ]
                        for j in range(24)
                    ]
                    for kind in KINDS
                ]
            )
            ds[a] = {
                "both": x.all(axis=2).astype(int),
                "items": x,
                "trigger": x[:, :, 0],
                "other": x[:, :, 1],
            }
        summ[p] = {
            a: {
                "both": int(z["both"].sum()),
                "trigger": int(z["trigger"].sum()),
                "other": int(z["other"].sum()),
                "by_kind": {
                    kind: {k: int(z[k][h].sum()) for k in ("both", "trigger", "other")}
                    for h, kind in enumerate(KINDS)
                },
            }
            for a, z in ds.items()
        }
        answer_switch[p] = {}
        for a, answers in rows[p].items():
            swapped = Counter()
            for kind in KINDS:
                for j in range(24):
                    base = f"{p}-{kind}-{j:02}-"
                    ids = [base + ask + "-direct" for ask in ("trigger", "other")]
                    labels = [Fraction(gold[p][i]) for i in ids]
                    assert labels[0] != labels[1]
                    vals = [answers[i]["answer"] for i in ids]
                    left, right = [Fraction(v) if v is not None else None for v in vals]
                    swapped["same_number_for_both_questions"] += (
                        left is not None and left == right
                    )
                    swapped["trigger_returns_other_answer"] += left == labels[1]
                    swapped["other_returns_trigger_answer"] += right == labels[0]
                    swapped["reciprocal_exchange"] += (
                        left == labels[1] and right == labels[0]
                    )
            answer_switch[p][a] = dict(swapped)
        for k in ("both", "trigger", "other"):
            byorder = [ds["select-" + o][k] - ds["execute-" + o][k] for o in ("a", "b")]
            pair.setdefault(p, {})[k] = {
                "select_vs_execute_by_order": {
                    o: delta_stats(d) for o, d in zip(("a", "b"), byorder, strict=True)
                },
                "select_vs_execute_average": stratified(np.mean(byorder, axis=0)),
                "verified_vs_W8": delta_stats(ds["verified"][k] - ds["W8"][k]),
            }
            for reg in ("select", "execute"):
                diff = [ds[reg + "-" + o][k] - ds["verified"][k] for o in ("a", "b")]
                pair[p][k][reg + "_vs_warm"] = {
                    "average": stratified(np.mean(diff, axis=0)),
                    "orders": {
                        o: delta_stats(d) for o, d in zip(("a", "b"), diff, strict=True)
                    },
                }
        if p == "direct":
            for a in BASE:
                models = {"direct": ds[a]["trigger"]}
                for form in ("reminder", "equation", "isolated"):
                    models[form] = np.array(
                        [
                            [
                                int(
                                    rows["hints"][a][
                                        f"direct-{kind}-{j:02}-trigger-{form}"
                                    ]["correct"]
                                )
                                for j in range(24)
                            ]
                            for kind in KINDS
                        ]
                    )
                diag[a] = {
                    k: {
                        "total": int(v.sum()),
                        "by_kind": {t: int(v[h].sum()) for h, t in enumerate(KINDS)},
                    }
                    for k, v in models.items()
                }
                # The ones-column borrow was balanced by design on the cake subtraction.
                diag[a]["trade_by_ones_borrow"] = {
                    form: {
                        "no_borrow": int(arr[0, ::2].sum()),
                        "borrow": int(arr[0, 1::2].sum()),
                    }
                    for form, arr in models.items()
                }
                for l, r in (
                    ("equation", "reminder"),
                    ("reminder", "direct"),
                    ("equation", "direct"),
                    ("isolated", "equation"),
                ):
                    d = models[l] - models[r]
                    diag[a][l + " vs " + r] = {
                        **delta_stats(d),
                        "by_kind": {
                            t: delta_stats(d[h], is_stratified=False)
                            for h, t in enumerate(KINDS)
                        },
                    }
    for p in ("grid", "gsm"):
        qs = cfg["panels"][p]
        rs = rows[p]
        grouped = {}
        for a, answers in rs.items():
            units = {}
            for q in qs:
                key = q["family"] if p == "grid" else q["id"]
                units.setdefault(key, []).append(answers[str(q["id"])]["correct"])
            grouped[a] = np.array([int(all(v)) for v in units.values()])
        summ[p] = {
            a: {
                "all": int(x.sum()),
                "units": len(x),
                "items": sum(v["correct"] for v in rs[a].values()),
            }
            for a, x in grouped.items()
        }
        set_arms = (*LEARNED, "W0")
        retained[p] = {
            a: delta_stats(grouped[a] - grouped["verified"], is_stratified=False)
            for a in set_arms
        }
        for reg in ("select", "execute"):
            retained[p][reg + "-average"] = interval(
                np.mean(
                    [grouped[reg + "-" + o] - grouped["verified"] for o in ("a", "b")],
                    axis=0,
                )
            )
        if p == "grid":
            for a in ("verified", *LEARNED):
                retained[p][a + "-focal"] = {
                    str(j): int(
                        all(
                            rs[a][str(q["id"])]["correct"]
                            for q in qs
                            if q["family"] == j
                        )
                    )
                    for j in (17, 25, 63, 26, 34, 35, 36, 42, 56, 67)
                }
    pk, keys = verified_packets("eq51*-input.jsonl")
    assert keys.issubset(used)
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "train_counts": counts,
            "generations": TOTAL,
            "archived_retention": 760,
            "blind_packets": pk,
            "new_blind": len(keys),
            "reused_blind": len(used - keys),
            "totals": summ,
            "diagnostic": diag,
            "paired": pair,
            "retention": retained,
            "free_answer_switch": answer_switch,
            "termination": {
                p: {
                    a: {
                        "truncated": sum(not v["eos"] for v in d.values()),
                        "unresolved": sum(v["answer"] is None for v in d.values()),
                    }
                    for a, d in rs.items()
                }
                for p, rs in rows.items()
            },
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    if not score():
        raise SystemExit("Awaiting generations or anonymous readings")
