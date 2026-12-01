"""Test paired free-generation robustness to permutations of the same BBH inventory."""

import random
import re
from collections import Counter
from fractions import Fraction

from writer_followup import read, save
from writer_kv23 import RUN, W8

SPLIT = "count-order"
DESIGN = RUN / "count-order-design.json"
NUM = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
VOCAB = {
    "animals": "bear bears cat cats chicken chickens cow cows dog dogs donkey donkeys duck ducks fish frog frogs goat goats mice mouse pig pigs rabbit rabbits snail snails snake snakes",
    "fruits": "apple apples banana bananas blackberries blackberry grape grapes nectarine nectarines orange oranges peach peaches plum plums raspberries raspberry strawberries strawberry",
    "musical instruments": "accordion accordions clarinet clarinets drum drums flute flutes piano pianos trombone trombones trumpet trumpets violin violins",
    "objects": "bed beds car cars chair chairs couch couches fridge fridges lamp lamps microwave microwaves oven ovens stove stoves table tables toaster toasters",
    "vegetables": "cabbage cabbages carrot carrots cauliflower cauliflowers garlic garlics onion onions potato potatoes yam yams",
}
CATEGORIES = {
    word: category for category, words in VOCAB.items() for word in words.split()
}
CATEGORIES.update(
    dict.fromkeys(
        (
            "head of broccoli",
            "heads of broccoli",
            "lettuce head",
            "lettuce heads",
            "stalk of celery",
            "stalks of celery",
        ),
        "vegetables",
    )
)


def parse(question):
    m = re.fullmatch(r"I have (.+)\. How many (.+) do I have\?", question)
    if m is None:
        raise ValueError(question)
    head, last = m[1].rsplit(", and ", 1)
    items = [*head.split(", "), last]
    for phrase in items:
        quantity, word = phrase.split(" ", 1)
        if quantity not in NUM or word not in CATEGORIES:
            raise ValueError(phrase)
    return items, m[2]


def render(items, category):
    return (
        "I have "
        + ", ".join(items[:-1])
        + ", and "
        + items[-1]
        + ". How many "
        + category
        + " do I have?"
    )


def recount(items, category):
    return sum(
        NUM[n]
        for n, word in (p.split(" ", 1) for p in items)
        if category == "objects" or CATEGORIES[word] == category
    )


def prepare():
    from transformers import AutoTokenizer

    from writer_placement import MODEL, chat_ids

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    original = read(RUN / "math-transfer-design.json")["math-transfer"]
    gold = read(RUN / "math-transfer-gold.json")
    panel, answers = [], {}
    for q in original:
        if q["task"] != "object_counting":
            continue
        base = q["id"]
        items, category = parse(q["question"])
        assert render(items, category) == q["question"] and recount(
            items, category
        ) == int(gold[str(base)])
        assert len(items) >= 2 and len(set(items)) == len(items)
        variants = {"reverse": items[::-1]}
        if len(items) >= 3:
            rng = random.Random(27112770 + base)
            while True:
                shuffled = rng.sample(items, len(items))
                if shuffled != items and shuffled != items[::-1]:
                    break
            variants["shuffle"] = shuffled
        for num, (variant, parts) in enumerate(variants.items(), 1):
            qid = num * 1000 + base
            question = render(parts, category)
            parsed, cat = parse(question)
            assert (
                cat == category
                and Counter(parsed) == Counter(items)
                and recount(parsed, cat) == int(gold[str(base)])
            )
            panel.append(
                {
                    "id": qid,
                    "base": base,
                    "variant": variant,
                    "category": category,
                    "n_terms": len(items),
                    "question": question,
                    "ids": chat_ids(tokenizer, question),
                    "site": q["site"],
                }
            )
            answers[str(qid)] = gold[str(base)]
    assert len(panel) == 477 and len({r["question"] for r in panel}) == len(panel)
    random.Random(27112771).shuffle(panel)
    design = {
        SPLIT: panel,
        "arms": ["W0", "W8"],
        "selection": "All original 250 BBH object_counting questions. Reverse the intact item-quantity phrases. For >=3 items add a seeded distinct permutation, preserving original grammar and question. For the 23 two-item lists, the original and reversal exhaust all orders. Each variant is independently recounted and uses the original device.",
        "primary": "W8 minus W0 in proportion of base questions correct in every tested unique order, paired percentile bootstrap 95% on original question IDs. No fitting. Also report three-order subgroup, per-order wins/losses and clustered order-averaged accuracy.",
        "vote": "Exploratory inference diagnostic. On each question use strict majority of the final numeric answers across all available unique orders. If no strict majority, return the original-order answer. Unresolved answers do not cast votes; denominator includes all orders. Compare both models and single-order baselines; extra generations count toward cost.",
    }
    if DESIGN.exists() and read(DESIGN) != design:
        raise ValueError("Frozen order study changed")
    save(DESIGN, design)
    save(RUN / "count-order-gold.json", answers)


def samples(partial):
    from answer_recovery import answer_key

    for q in read(DESIGN)[SPLIT]:
        for arm in ("W0", "W8"):
            path = RUN / SPLIT / arm / f"{q['id']}.json"
            if partial and not path.exists():
                continue
            r = read(path)
            assert (r["id"], r["site"], r["arm"], r["mode"], r["depth"]) == (
                q["id"],
                q["site"],
                arm,
                "own",
                24,
            )
            assert tuple(r["sources"]) == (() if arm == "W0" else W8)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield (
                q,
                r,
                answer_key(f"bbh-inventory-{q['base']}-{q['variant']}", r["text"]),
            )


def summarize(results):
    import numpy as np

    from writer_followup_score import math_pair

    panel = read(DESIGN)[SPLIT]
    original = read(RUN / "math-transfer-scores.json")["rows"]
    variants = {}
    for q in panel:
        variants.setdefault(q["base"], {})[q["variant"]] = q["id"]
    ids = sorted(variants)
    assert len(ids) == 250 and all(
        set(v) == {q["id"] for q in panel} for v in results.values()
    )
    records = {a: {} for a in original}
    for a, d in records.items():
        for i, v in variants.items():
            rows = {
                "original": original[a][str(i)],
                **{tag: results[a][qid] for tag, qid in v.items()},
            }
            labels = {
                tag: (Fraction(row["answer"]) if row["answer"] is not None else None)
                for tag, row in rows.items()
            }
            votes = Counter(x for x in labels.values() if x is not None)
            majority = next((x for x, n in votes.items() if n * 2 > len(rows)), None)
            vote = labels["original"] if majority is None else majority
            correct = {tag: row["correct"] for tag, row in rows.items()}
            d[i] = {
                **correct,
                "orders": len(rows),
                "robust": all(correct.values()),
                "always_wrong": not any(correct.values()),
                "mean": sum(correct.values()) / len(rows),
                "consistent": len(set(labels.values())) == 1
                and labels["original"] is not None,
                "majority": vote == Fraction(rows["original"]["gold"]),
                "strict_vote_available": majority is not None,
                "vote_answer": str(vote) if vote is not None else None,
                "answers": {t: r["answer"] for t, r in rows.items()},
                "gold": rows["original"]["gold"],
            }

    def flags(arm, field, subset):
        return {i: {"correct": records[arm][i][field]} for i in subset}

    def compare(a, x, b, y, subset):
        return math_pair(flags(a, x, subset), flags(b, y, subset), subset)

    three = [i for i in ids if records["W0"][i]["orders"] == 3]
    fields = {
        key: compare("W8", key, "W0", key, three if key == "shuffle" else ids)
        for key in (
            "original",
            "reverse",
            "shuffle",
            "robust",
            "majority",
            "consistent",
        )
    }
    diffs = np.array([records["W8"][i]["mean"] - records["W0"][i]["mean"] for i in ids])
    samples = np.random.default_rng(27112772).choice(diffs, (25000, len(ids))).mean(1)
    strata = {}
    for n, w in ((True, False), (False, True), (True, True), (False, False)):
        sub = [
            i
            for i in ids
            if (records["W0"][i]["original"], records["W8"][i]["original"]) == (n, w)
        ]
        strata[f"W0-{int(n)}_W8-{int(w)}"] = {
            "n": len(sub),
            "exclusive_all_orders": {
                a: sum(
                    records[a][i]["robust"] and records[b][i]["always_wrong"]
                    for i in sub
                )
                for a, b in (("W8", "W0"), ("W0", "W8"))
            },
            "robust": {a: sum(records[a][i]["robust"] for i in sub) for a in records},
            "majority": {
                a: sum(records[a][i]["majority"] for i in sub) for a in records
            },
        }
    cohorts = {"pure": [], "distractors": []}
    for q in panel:
        if q["variant"] != "reverse":
            continue
        items, category = parse(q["question"])
        group = (
            "pure"
            if all(
                category == "objects" or category == CATEGORIES[t.split(" ", 1)[1]]
                for t in items
            )
            else "distractors"
        )
        cohorts[group].append(q["base"])
    cohort_scores = {
        name: {
            key: compare("W8", key, "W0", key, subset)
            for key in ("original", "reverse", "robust", "majority")
        }
        for name, subset in cohorts.items()
    }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "by_metric": fields,
            "three_order_robust": compare("W8", "robust", "W0", "robust", three),
            "recall_original_strata": strata,
            "category_composition": cohort_scores,
            "order_mean_accuracy": {
                **{
                    a: sum(d[i]["mean"] for i in ids) / len(ids)
                    for a, d in records.items()
                },
                "paired_question_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            },
            "vote_vs_original": {
                a: compare(a, "majority", a, "original", ids) for a in records
            },
            "base_rows": records,
            "generation_rows": results,
        },
    )


if __name__ == "__main__":
    prepare()
