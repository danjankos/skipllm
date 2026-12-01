"""Ask two category questions about one identical inventory made of disjoint BBH lists."""

import random
from collections import defaultdict
from fractions import Fraction

from writer_count_order import CATEGORIES, parse, recount, render
from writer_followup import read, save
from writer_kv23 import RUN, W8

SPLIT = "count-select"
DESIGN = RUN / "count-select-design.json"
ARMS = ("W0", "native-decode", "native-prompt", "W8")


def prepare():
    import networkx as nx
    from transformers import AutoTokenizer

    from writer_placement import MODEL, chat_ids

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    originals = read(RUN / "math-transfer-design.json")["math-transfer"]
    old_gold = read(RUN / "math-transfer-gold.json")
    pure = {}
    for r in originals:
        if r["task"] != "object_counting":
            continue
        items, c = parse(r["question"])
        if c != "objects" and all(
            CATEGORIES[phrase.split(" ", 1)[1]] == c for phrase in items
        ):
            pure[r["id"]] = (r, items, c, int(old_gold[str(r["id"])]))
    rng = random.Random(27112774)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(pure))
    for i, (r, x, c, g) in sorted(pure.items()):
        for j, (s, y, d, h) in sorted(pure.items()):
            if i < j and r["site"] == s["site"] and c != d and g != h:
                graph.add_edge(
                    i, j, weight=-abs(len(x) - len(y)) * 100000 + rng.randrange(1000)
                )
    # Maximize coverage, then match lengths; seeded edge weights resolve ties.
    pairs = sorted(
        sorted(e) for e in nx.max_weight_matching(graph, maxcardinality=True)
    )
    panel = []
    answers = {}
    used = set()
    for pair, (i, j) in enumerate(pairs):
        r, x, c, g = pure[i]
        s, y, d, h = pure[j]
        assert i not in used and j not in used
        used.update((i, j))
        labels = [0] * len(x) + [1] * len(y)
        rng.shuffle(labels)
        streams = [iter(x), iter(y)]
        items = [next(streams[k]) for k in labels]
        assert (
            recount(items, c) == g
            and recount(items, d) == h
            and len(items) == len(set(items))
        )
        for side, (source, cat, value) in enumerate(((i, c, g), (j, d, h))):
            idx = 2 * pair + side
            question = render(items, cat)
            assert parse(question) == (items, cat)
            panel.append(
                {
                    "id": idx,
                    "inventory": pair,
                    "source_id": source,
                    "other_source_id": j if side == 0 else i,
                    "category": cat,
                    "question": question,
                    "ids": chat_ids(tok, question),
                    "site": r["site"],
                }
            )
            answers[str(idx)] = str(value)
    assert len(pairs) >= 70 and len(used) == 2 * len(pairs)
    rng.shuffle(panel)
    design = {
        SPLIT: panel,
        "eligible_sources": len(pure),
        "unmatched_ids": sorted(set(pure) - used),
        "matched_source_pairs": pairs,
        "arms": list(ARMS),
        "seed": 27112774,
        "protocol": "Synthetic paired control from pure BBH inventories, using each source at most once. Pair distinct named categories, different known totals, identical original GPU, maximize coverage then minimize inventory length disparity. Randomly interleave phrases preserving within-source order. Ask both original category questions of the same inventory. Compare all-native W0, all-W8, native prefill/W8 decode, W8 prefill/native decode at 24 layers and 2048 tokens. No fitting. Prefill produces the first output token.",
        "primary": "Paired proportion of inventories with BOTH category answers correct, W8 vs W0. Bootstrap and exact McNemar on inventories, not on individual related prompts. Secondary factorial contrasts on both-correct, clustered per-answer accuracy, paired original pure vs mixed W0/W8, and identical numeric output to two distinct target totals.",
    }
    if DESIGN.exists() and read(DESIGN) != design:
        raise ValueError("Frozen category study differs")
    save(DESIGN, design)
    save(RUN / "count-select-gold.json", answers)


def phase_samples(partial, split, panel, question_key):
    from answer_recovery import answer_key

    modes = {
        "W0": ((), ()),
        "W8": (W8, W8),
        "native-prompt": ((), W8),
        "native-decode": (W8, ()),
    }
    for q in panel:
        for arm in ARMS:
            path = RUN / split / arm / f"{q['id']}.json"
            if partial and not path.exists():
                continue
            r = read(path)
            assert (r["id"], r["site"], r["arm"], r["depth"]) == (
                q["id"],
                q["site"],
                arm,
                24,
            )
            prefill, decode = modes[arm]
            assert tuple(r["sources"]) == decode
            if prefill != decode:
                assert (
                    r["mode"] == "phase"
                    and tuple(r["prefill_sources"]) == prefill
                    and tuple(r["decode_sources"]) == decode
                    and r["phase_checks"]["cache_and_logits_exact"]
                )
            else:
                assert r["mode"] == "own"
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield (
                q,
                r,
                answer_key(question_key(q), r["text"]),
            )


def samples(partial):
    return phase_samples(
        partial,
        SPLIT,
        read(DESIGN)[SPLIT],
        lambda q: f"bbh-matched-category-{q['inventory']}-{q['category']}",
    )


def summarize(results):
    import numpy as np

    from writer_followup_score import math_pair
    from writer_gdn_placement import contrasts

    panel = read(DESIGN)[SPLIT]
    original = read(RUN / "math-transfer-scores.json")["rows"]
    buckets = defaultdict(list)
    for q in panel:
        buckets[q["inventory"]].append(q)
    assert all({q["id"] for q in panel} == set(v) for v in results.values())
    units = {a: {} for a in ARMS}
    pure = {a: {} for a in ("W0", "W8")}
    for inv, pair in buckets.items():
        one, two = pair
        assert (
            one["question"].split(". How many ")[0]
            == two["question"].split(". How many ")[0]
        )
        for a in ARMS:
            left, right = [results[a][r["id"]] for r in pair]
            assert left["gold"] != right["gold"]
            pred, other = left["answer"], right["answer"]
            target, foil = Fraction(left["gold"]), Fraction(right["gold"])
            numeric = [Fraction(x) if x is not None else None for x in (pred, other)]
            units[a][inv] = {
                "correct": left["correct"] and right["correct"],
                "n_correct": int(left["correct"]) + int(right["correct"]),
                "same_answer": pred is not None
                and other is not None
                and Fraction(pred) == Fraction(other),
                "answer_matches_other_category": int(numeric[0] == foil)
                + int(numeric[1] == target),
                "answer_matches_all_items": sum(x == target + foil for x in numeric),
            }
        for a, arm_rows in pure.items():
            ref = [original[a][str(q["source_id"])] for q in pair]
            assert all(
                x["gold"] == results[a][r["id"]]["gold"] for x, r in zip(ref, pair)
            )
            arm_rows[inv] = {
                "correct": all(x["correct"] for x in ref),
                "n_correct": sum(x["correct"] for x in ref),
            }
    ids = sorted(buckets)
    d = np.array(
        [(units["W8"][i]["n_correct"] - units["W0"][i]["n_correct"]) / 2 for i in ids]
    )
    ci = np.quantile(
        np.random.default_rng(27112775).choice(d, (30000, len(ids))).mean(1),
        [0.025, 0.975],
    )
    summary = {
        a: {
            "answers_correct": sum(s["n_correct"] for s in v.values()),
            "both_correct": sum(s["correct"] for s in v.values()),
            "same_numeric_answer": sum(s["same_answer"] for s in v.values()),
            "wrong_answers_matching_other_category": sum(
                s["answer_matches_other_category"] for s in v.values()
            ),
            "wrong_answers_matching_all_items": sum(
                s["answer_matches_all_items"] for s in v.values()
            ),
            "truncated": sum(not r["eos"] for r in results[a].values()),
        }
        for a, v in units.items()
    }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "n_inventories": len(ids),
            "summary": summary,
            "primary": math_pair(units["W8"], units["W0"], ids),
            "clustered_per_answer_w8_minus_w0_95": ci.tolist(),
            "factorial": contrasts(
                units, ids, arms=ARMS, labels=("W8_prefill", "W8_decode", "interaction")
            ),
            "mixed_vs_original_pure": {
                a: math_pair(units[a], pure[a], ids) for a in pure
            },
            "inventory_rows": units,
            "generation_rows": results,
        },
    )


if __name__ == "__main__":
    prepare()
