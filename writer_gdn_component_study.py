"""Final-answer test of splitting GDN query and update sources with matched kernels."""

import argparse
from fractions import Fraction

import torch

from writer_followup import greedy_decode, read, save
from writer_gdn_components import component_route
from writer_gdn_placement import A, B, contrasts
from writer_kv23 import RUN, W8
from writer_trial import conditional

SPLIT = "gdn-components"
PLAN = RUN / "gdn-component-design.json"
SELECTED = RUN / "gdn-component-selected.json"
SOURCES = {
    "split-20-20": (20, 20),
    "split-18-20": (18, 20),
    "split-20-18": (20, 18),
    "split-18-18": (18, 18),
}
BASE, Q, STATE, BOTH = tuple(SOURCES)


def freeze():
    plan = {
        SPLIT: read(RUN / "coverage-design.json")["coverage-dev"],
        "source_pairs_q_state": {a: list(s) for a, s in SOURCES.items()},
        "selection": "Use only enriched96, disjoint from natural512. Select the single moved GDN with more final-answer correctness changes vs W8 (wins plus losses), ties to 22. Never use natural512 intervention outcomes for selection.",
        "primary": "Natural512 paired final answers; 2x2 factorial query source and state source. All 4 arms implement an unfused Q and KV split with identical projection widths. Simultaneous 95% Bonferroni-bootstrap intervals over both marginal effects and their interaction.",
        "implementation_control": "Compare split20/20 and split18/18 against their respective original fused kernels on the same questions. Fixed W8 cap 20, frozen weights, 24 layers, same prompt and hardware, 2048 tokens. Extra full-width double projection is used solely for numerical tests.",
        "state_definition": "State source supplies K,V,a,b and their convolution inputs. Q source includes the Q-channel convolution history. Output gating remains at reader. No independent late input or extra persistent cache.",
    }
    if PLAN.exists() and read(PLAN) != plan:
        raise ValueError("Component study design changed")
    save(PLAN, plan)


def select():
    from writer_followup_score import extract
    from writer_gdn_placement import samples
    from writer_kv23_score import blind_readings

    assert PLAN.exists()
    old = read(RUN / "bank-recovery-scores.json")["rows"]["W8"]
    readings = blind_readings()
    outcomes = {A: {}, B: {}}
    for q, r, k in samples(True, panel="enriched", arms=(A, B)):
        a = readings.get(k) or extract(r)
        if a is None:
            continue
        i = str(q["id"])
        correct = a["answer"] is not None and Fraction(a["answer"]) == Fraction(
            old[i]["gold"]
        )
        outcomes[r["arm"]][i] = bool(correct)
    if any(set(v) != set(old) for v in outcomes.values()):
        return False
    flips = {
        arm: sum(ok != old[i]["correct"] for i, ok in v.items())
        for arm, v in outcomes.items()
    }
    result = {
        "bank": 21 if flips[A] > flips[B] else 22,
        "selection_questions": 96,
        "flips": flips,
        "correct_by_id": outcomes,
    }
    if SELECTED.exists() and read(SELECTED) != result:
        raise ValueError("Selection changed")
    save(SELECTED, result)
    return True


@torch.inference_mode()
def generate(model, tok, q, arm, bank):
    query, state = SOURCES[arm]
    with component_route(model.model.language_model.layers, bank, query, state):
        out = greedy_decode(
            model,
            tok,
            q,
            lambda ids, cache: conditional(model, ids, cache),
            max_new_tokens=2048,
        )
    return {
        **out,
        "bank": bank,
        "query_source": query,
        "state_source": state,
        "sources": W8,
        "projection": "split",
    }


def samples(partial):
    from answer_recovery import answer_key

    bank = read(SELECTED)["bank"]
    fused = f"gdn{bank}-18"
    for q in read(PLAN)[SPLIT]:
        for arm in ("W0", "W8", fused, *SOURCES):
            folder = (
                "coverage-dev"
                if arm in ("W0", "W8")
                else "gdn-placement"
                if arm == fused
                else SPLIT
            )
            p = RUN / folder / arm / f"{q['id']}.json"
            if partial and not p.exists():
                continue
            r = read(p)
            assert (r["id"], r["arm"], r["site"], r["depth"]) == (
                q["id"],
                arm,
                q["site"],
                24,
            )
            assert (0 < r["steps"] <= 2048) and (r["eos"] or r["steps"] == 2048)
            assert {"local": "4090", "x570": "9700", "diamond": "MI250"}[
                q["site"]
            ] in r["gpu"]
            if arm in SOURCES:
                assert (
                    r["bank"] == bank
                    and (r["query_source"], r["state_source"]) == SOURCES[arm]
                    and r["projection"] == "split"
                    and tuple(r["sources"]) == W8
                )
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def summarize(results):
    from writer_followup_score import math_pair

    bank = read(SELECTED)["bank"]
    fused = f"gdn{bank}-18"
    ids = sorted(results[BASE])
    assert len(ids) == 512 and all(set(v) == set(ids) for v in results.values())

    def comparisons(subset):
        return {
            a + " vs " + b: math_pair(results[a], results[b], subset)
            for a, b in (
                (Q, BASE),
                (STATE, BASE),
                (BOTH, BASE),
                (Q, STATE),
                (BOTH, Q),
                (BOTH, STATE),
                (BASE, "W8"),
                (BOTH, fused),
                (Q, "W8"),
                (STATE, "W8"),
            )
        }

    strata = {}
    for native, w8 in ((True, False), (False, True), (True, True), (False, False)):
        subset = [
            i
            for i in ids
            if results["W0"][i]["correct"] == native
            and results["W8"][i]["correct"] == w8
        ]
        strata[f"W0-{int(native)}_W8-{int(w8)}"] = {
            "n": len(subset),
            "correct": {
                a: sum(v[i]["correct"] for i in subset) for a, v in results.items()
            },
            "pairs": comparisons(subset),
        }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "bank": bank,
            "correct": {
                a: sum(r["correct"] for r in v.values()) for a, v in results.items()
            },
            "truncated": {
                a: sum(not r["eos"] for r in v.values()) for a, v in results.items()
            },
            "factorial": contrasts(
                results,
                ids,
                arms=tuple(SOURCES),
                labels=("move_query", "move_state", "interaction"),
            ),
            "pairs": comparisons(ids),
            "strata": strata,
            "rows": results,
        },
    )


def profile(site):
    from statistics import median

    from writer_bridge import relocated
    from writer_followup import route
    from writer_gdn_placement import mapping
    from writer_placement import data, load
    from writer_sublayer import time_layouts

    model, _ = load()
    layers = model.model.language_model.layers
    bank = read(SELECTED)["bank"]
    moved = f"gdn{bank}-18"
    layouts = {
        "W0": lambda: route(model, (), 24),
        "W8": lambda: route(model, W8, 24),
        moved: lambda: relocated(layers, 16, [24], source_by_bank=mapping(moved)),
    }
    layouts.update(
        {
            arm: lambda x=q, y=s: component_route(layers, bank, x, y)
            for arm, (q, s) in SOURCES.items()
        }
    )
    times, counts = time_layouts(model, layouts, data()["test"][32:41])
    for arm in SOURCES:
        assert (
            counts[arm]["matrix_flops"] == counts["W8"]["matrix_flops"]
            and counts[arm]["cache_bytes_41"] == counts["W8"]["cache_bytes_41"]
        )
    save(
        RUN / f"gdn-component-profile-{site}.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "bank": bank,
            "protocol": "One warm-up then 8 paired passages, randomized order; B1, 40 prompt tokens, 32 forced cached steps per arm. Synchronized wall time including argmax. Whole-model eager latency.",
            "counts": counts,
            "trials": times,
            "median_ms": {arm: median(t[arm] for t in times) for arm in layouts},
            "median_paired_ratio_to_W8": {
                arm: median(t[arm] / t["W8"] for t in times) for arm in layouts
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "select", "profile"))
    p.add_argument("site", nargs="?")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "profile":
        profile(args.site)
    elif not select():
        raise SystemExit(2)
