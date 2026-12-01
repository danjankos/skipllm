"""Unseen inventory ordering with native versus W8 prompt/decode interventions."""

import random
from collections import Counter

from writer_count_order import parse, recount, render
from writer_count_select import ARMS, phase_samples
from writer_followup import read, save
from writer_kv23 import RUN

SPLIT = "count-phase"
DESIGN = RUN / (SPLIT + "-design.json")


def prepare():
    from transformers import AutoTokenizer

    from writer_placement import MODEL, chat_ids

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    original = read(RUN / "math-transfer-design.json")["math-transfer"]
    prior = read(RUN / "count-order-design.json")["count-order"]
    variants = {}
    for r in prior:
        variants.setdefault(r["base"], set()).add(r["question"])
    old_gold = read(RUN / "math-transfer-gold.json")
    rows, gold = [], {}
    for r in original:
        idx = r["id"]
        if len(variants.get(idx, ())) != 2:
            continue
        items, cat = parse(r["question"])
        rng = random.Random(27112777 + idx)
        while True:
            q = render(rng.sample(items, len(items)), cat)
            if q != r["question"] and q not in variants[idx]:
                break
        changed, category = parse(q)
        assert (
            category == cat
            and Counter(changed) == Counter(items)
            and recount(changed, cat) == int(old_gold[str(idx)])
        )
        rows.append(
            {
                "id": idx,
                "question": q,
                "ids": chat_ids(tok, q),
                "site": r["site"],
                "category": cat,
            }
        )
        gold[str(idx)] = old_gold[str(idx)]
    assert len(rows) == 227 and len({r["question"] for r in rows}) == 227
    design = {
        SPLIT: rows,
        "arms": list(ARMS),
        "seed": 27112777,
        "protocol": "Follow-up motivated by first permutation contrast. Same 227 previously examined source questions with >=3 items. Uniform seeded permutation rejected if equal to original, reversal, or prior shuffle; every output recounts to the same known total. Same GPU, greedy 2048, 24 layers, four native/W8 prefill-decode combinations. Primary W8 vs W0 paired final correctness on this held-out order, not new questions. Secondary factorial phase effects with simultaneous intervals, and changes across all four orders clustered by original question.",
    }
    if DESIGN.exists() and read(DESIGN) != design:
        raise ValueError("Frozen phase ordering differs")
    save(DESIGN, design)
    save(RUN / (SPLIT + "-gold.json"), gold)


def samples(partial):
    return phase_samples(
        partial,
        SPLIT,
        read(DESIGN)[SPLIT],
        lambda q: f"bbh-inventory-new-order-{q['id']}",
    )


def summarize(results):
    import numpy as np

    from writer_followup_score import math_pair
    from writer_gdn_placement import contrasts

    ids = sorted(q["id"] for q in read(DESIGN)[SPLIT])
    assert len(ids) == 227 and all(set(ids) == set(v) for v in results.values())
    old = read(RUN / "count-order-scores.json")["base_rows"]
    endpoints = {"W0": {}, "W8": {}}
    strict = {a: {} for a in endpoints}
    for a, arm_scores in endpoints.items():
        for i in ids:
            r = old[a][str(i)]
            accuracies = [r[k] for k in ("original", "reverse", "shuffle")] + [
                results[a][i]["correct"]
            ]
            arm_scores[i] = sum(accuracies) / 4
            strict[a][i] = {"correct": all(accuracies)}
    diffs = np.array([endpoints["W8"][i] - endpoints["W0"][i] for i in ids])
    draws = (
        np.random.default_rng(27112778).choice(diffs, (30000, len(ids))).mean(axis=1)
    )
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "summary": {
                a: {
                    "correct": sum(v[i]["correct"] for i in ids),
                    "truncated": sum(not v[i]["eos"] for i in ids),
                }
                for a, v in results.items()
            },
            "primary": math_pair(results["W8"], results["W0"], ids),
            "phase_contrasts": contrasts(
                results,
                ids,
                arms=ARMS,
                labels=("W8_prefill", "W8_decode", "interaction"),
            ),
            "simple_effects": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("native-prompt", "W0"),
                    ("native-decode", "W0"),
                    ("W8", "native-prompt"),
                    ("W8", "native-decode"),
                )
            },
            "four_order_robust": math_pair(strict["W8"], strict["W0"], ids),
            "four_order_mean": {
                **{a: sum(v.values()) / len(ids) for a, v in endpoints.items()},
                "diff_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
            },
            "rows": results,
        },
    )


if __name__ == "__main__":
    prepare()
