"""Validate new single-token interventions and match their control trajectories before training."""

import random
from collections import Counter
from functools import cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from writer_followup import read
from writer_label_replication import DESIGN, ORD, ORIGINAL_PLAN, ROOT, SEED_ROOT
from writer_onpolicy import KINDS, checked_base
from writer_task_policy import freeze, sha

ACQ = ROOT / "acquire"
SCORES = ROOT / "acquire-scores.json"


def complete():
    for q in read(DESIGN)["panels"]["acquire"]:
        i = str(q["id"]) + ".json"
        f = ACQ / "selection" / i
        if not f.exists():
            return False
        sel = read(f)
        if any(
            not (ACQ / k / i).exists() for k, p in sel["items"].items() if p is not None
        ):
            return False
    return True


def score():
    from fractions import Fraction

    from writer_followup_score import extract
    from writer_kv23_score import blind_readings
    from writer_onpolicy_score import samples

    if not complete():
        return False
    cfg = read(DESIGN)
    gold = read(ROOT / "acquire-gold.json")
    rows = {a: {} for a in ("W0", "verified", *KINDS)}
    blind = blind_readings()
    for q, r, key in samples("acquire", root=ROOT, design=DESIGN):
        i = str(q["id"])
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        rows[r["arm"]][i] = {
            "key": key,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[i]),
            "eos": r["eos"],
        }
    labels = []
    for q in cfg["panels"]["acquire"]:
        i = q["id"]
        key = str(i)
        f = key + ".json"
        sel = read(ACQ / "selection" / f)
        assert (
            sel["student_tokens_sha256"]
            == checked_base("acquire", "verified", q, cfg, ROOT)["generated_ids_sha256"]
        )
        assert (
            sel["native_tokens_sha256"]
            == checked_base("acquire", "W0", q, cfg, ROOT)["generated_ids_sha256"]
        )
        for kind, p in sel["items"].items():
            assert (p is not None) == (key in rows[kind])
            if p and rows[kind][key]["correct"] != rows["verified"][key]["correct"]:
                labels.append(
                    {
                        "id": i,
                        "kind": kind,
                        "group": "recover"
                        if rows[kind][key]["correct"]
                        else "preserve",
                    }
                )
    freeze(
        SCORES,
        {
            "design_sha256": sha(DESIGN),
            "rows": rows,
            "labels": labels,
            "interventions": {k: len(rows[k]) for k in KINDS},
            "raw_generations": sum(len(d) for d in rows.values()),
        },
    )
    return True


def prepare_plans():
    cfg = read(DESIGN)
    src = read(SCORES)
    prev = read(ORIGINAL_PLAN)
    assert src["design_sha256"] == sha(DESIGN) and cfg["old_plan_sha256"] == sha(
        ORIGINAL_PLAN
    )
    questions = {q["id"]: q for q in cfg["panels"]["acquire"]}
    rows = src["rows"]
    labels = src["labels"]
    changed = {x["id"] for x in labels}
    all_protect = [x for x in labels if x["group"] == "preserve"]
    all_repair = [x for x in labels if x["group"] == "recover"]
    stable_ids = sorted(set(questions) - changed)
    eligible = {
        k: {
            i
            for i in stable_ids
            if rows["verified"][str(i)]["correct"]
            and rows[k].get(str(i), {}).get("correct")
        }
        for k in KINDS
    }

    @cache
    def intervention(i, k):
        v = read(ACQ / k / f"{i}.json")
        return v["point"]["at"], v["student_margin"]

    cost = np.full((len(all_protect), len(stable_ids)), np.inf)
    for n, x in enumerate(all_protect):
        k = x["kind"]
        i = x["id"]
        at, margin = intervention(i, k)
        for j, other in enumerate(stable_ids):
            if (
                other not in eligible[k]
                or questions[i]["site"] != questions[other]["site"]
                or rows["W0"][str(i)]["correct"] != rows["W0"][str(other)]["correct"]
            ):
                continue
            ot, og = intervention(other, k)
            cost[n, j] = abs(at - ot) / 64 + abs(margin - og)
    # Dummy columns permit unmatched rare device/answer strata; their cost maximizes real cardinality.
    penalty = (1 + max(cost[np.isfinite(cost)], default=0)) * (1 + len(all_protect))
    full = np.column_stack(
        (cost, np.full((len(all_protect), len(all_protect)), penalty))
    )
    ix, js = linear_sum_assignment(full)
    feasible = [
        all_protect[n] for n, j in zip(ix, js, strict=True) if j < len(stable_ids)
    ]
    rng = random.Random(cfg["selection_seed"])

    def pick(pool, group):
        items = list(pool)
        rng.shuffle(items)
        slots = [x["kind"] for x in prev["rows"] if x["group"] == group]
        picked = [None] * len(slots)
        for n, kind in enumerate(slots):
            j = next((j for j, x in enumerate(items) if x["kind"] == kind), None)
            if j is not None:
                picked[n] = items.pop(j)
        for n, x in enumerate(picked):
            if x is None and items:
                picked[n] = items.pop(0)
        return picked

    fixes = pick(all_repair, "recover")
    protects = pick(feasible, "preserve")
    subset = [all_protect.index(x) for x in protects if x is not None]
    ix, js = linear_sum_assignment(cost[subset, :])
    assert list(ix) == list(range(len(subset)))
    pairs = {
        (all_protect[n]["id"], all_protect[n]["kind"]): (
            stable_ids[j],
            float(cost[n, j]),
        )
        for n, j in zip(subset, js, strict=True)
    }
    fillers = [
        (i, k)
        for i in stable_ids
        if i not in {j for j, _ in pairs.values()}
        for k in KINDS
        if i in eligible[k]
    ]
    rng.shuffle(fillers)

    def fallback():
        i, k = fillers.pop()
        fillers[:] = [p for p in fillers if p[0] != i]
        return {"id": i, "kind": k, "group": "context"}

    selected = {}
    old_protect = [x for x in prev["rows"] if x["group"] == "preserve"]
    for old, x in zip(old_protect, protects, strict=True):
        selected[old["id"], old["kind"]] = x
    fi = iter(fixes)
    chosen = []
    for old in prev["rows"]:
        g = old["group"]
        k = old["kind"]
        if g == "recover":
            x = next(fi)
        elif g == "preserve":
            x = selected[old["id"], k]
        else:
            partner = selected[old["paired_id"], k]
            x = None
            if partner:
                pk = partner["kind"]
                pid = partner["id"]
                j, c = pairs[pid, pk]
                x = {
                    "id": j,
                    "kind": pk,
                    "group": "stable",
                    "paired_id": pid,
                    "matching_cost": c,
                }
        x = x or fallback()
        i = x["id"]
        f = str(i) + ".json"
        pt = read(ACQ / "selection" / f)["items"][x["kind"]]
        base = checked_base("acquire", "verified", questions[i], cfg, ROOT)
        at = pt["at"]
        target = pt["teacher"] if x["group"] == "recover" else pt["warm"]
        assert base["span_token_ids"][at] == pt["warm"] != pt["teacher"]
        chosen.append(
            {
                **x,
                "at": at,
                "target": target,
                "student": pt["warm"],
                "teacher": pt["teacher"],
                "ids": questions[i]["ids"] + base["span_token_ids"][:at] + [target],
                "student_sha256": base["generated_ids_sha256"],
            }
        )
    assert len(chosen) == len(prev["rows"]) == 55
    selected_counts = Counter(x["group"] for x in chosen)
    assert selected_counts["preserve"] == selected_counts["stable"]
    assert len({(x["id"], x["kind"]) for x in chosen}) == 55
    for s in ORD:
        template = ORIGINAL_PLAN if s == "original" else SEED_ROOT / s / "plan.json"
        plan = read(template)
        freeze(
            ROOT / s / "plan.json",
            {
                "design_sha256": sha(DESIGN),
                "source_scores": sha(SCORES),
                "source_order": sha(template),
                "rows": chosen,
                "epochs": plan["epochs"],
                "per_epoch": dict(selected_counts),
            },
        )
    freeze(
        ROOT / "selection.json",
        {
            "design_sha256": sha(DESIGN),
            "source_scores": sha(SCORES),
            "available": dict(Counter(x["group"] + "-" + x["kind"] for x in labels)),
            "selected": dict(Counter(x["group"] + "-" + x["kind"] for x in chosen)),
            "feasible_protect": len(feasible),
            "changed_questions": len(changed),
            "training_questions": len({x["id"] for x in chosen}),
            "plans": {s: sha(ROOT / s / "plan.json") for s in ORD},
        },
    )


if __name__ == "__main__":
    if not complete():
        raise SystemExit("Waiting for acquisition trajectories and interventions")
    if not score():
        raise SystemExit("Waiting for blind readings")
    prepare_plans()
