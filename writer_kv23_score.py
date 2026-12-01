"""Blind extraction, paired math scores, and length/truncation summaries for W8 at depth 24."""

import argparse
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction
from statistics import mean, median

import numpy as np

from answer_recovery import answer_key, checked_reading, jsonlines
from writer_followup import RUN as PRIOR
from writer_followup import read, save
from writer_followup_score import extract, math_pair
from writer_kv23 import RUN, W8

ARMS = {
    **{k: ("W0","W8","uniform","at-fork","anywhere","near-matched") for k in ("position-new","position-prior")},
    "task-fresh": ("W8","W0","uniform","conditional","shuffled"),
    "task-previous": ("W8","W0","uniform","conditional","shuffled"),
    "folded-ridge": ("W8","W0","human-all","human-gdn","human-kv","rollout-all","rollout-gdn","rollout-kv"),
    "window-layers": ("W8","gdn21","gdn22","gdn","kv","gdn21-kv","gdn22-kv","write-only"),
    "window-banks": ("W8", "kv", "gdn", "write-only"),
    "online-pulse": ("W0", "W8", "on-equals", "on-position"),
    "reasoning-memory": ("W8", "write-only", "text-only", "pulse-line"),
    "reasoning-pulse": ("W8", "pulse-leading", "pulse-line", "pulse-trailing"),
    "reasoning-handoff": ("W8", "carry-before", "carry-after", "rebuild-before", "rebuild-after"),
    "count-phase": ("W0", "native-decode", "native-prompt", "W8"),
    "count-select": ("W0", "native-decode", "native-prompt", "W8"),
    "count-order": ("W0", "W8"),
    "math-transfer": ("W0", "W8"),
    "gdn-components": ("split-20-20", "split-18-20", "split-20-18", "split-18-18"),
    "gdn-placement": ("W0", "W8", "gdn21-18", "gdn22-18", "gdn21-22-18"),
    "bank-recovery": ("W0", "W8", "own-gdn", "own-kv"),
    "coverage-dev": ("W0", "W8", "target23", "early-targets", "spread-targets"),
    "diagnostic": ("W8", "oracle"),
    "ffnsource-repl": ("W0", "W8", "target23", "ffn19-full"),
    "ffnsource-long": ("W0", "W8", "target23", "ffn19-full"),
    "ffnsource-dev": (
        "W0",
        "W8",
        "mid19-full",
        "mid19-skip",
        "ffn19-full",
        "ffn19-skip",
    ),
    "sublayer-dev": ("W0", "W11", "W8", "mid19-full", "mid19-skip"),
    "confirm": ("W8", "target23", "multi"),
    "phase-dev": ("W0", "W8", "native-prompt", "native-decode"),
    "native-dev": ("W0", "W8", "target23"),
    "retention-dev": ("W0", "W8", "target23"),
    "retention-long": ("W0", "W8", "target23"),
    "joint-dev": ("W8", "joint-k", "joint-v", "target23", "k23", "v23"),
    "component-dev": ("W8", "target23", "k23", "v23"),
    "component-test": ("W8", "v23"),
    "value-math": ("W8", "v-own23", "v-plus-ffn22", "v-omit-ffn22"),
}


def samples(split, partial=False):
    if split == "equation-training":
        from writer_equation_score import samples as equation_samples
        yield from equation_samples(partial)
        return
    if split == "cash-layout":
        from writer_amount_layout import samples as layout_samples
        yield from layout_samples(partial)
        return
    if split == "cash-short":
        from writer_amount_story import samples as short_samples
        yield from short_samples(partial)
        return
    if split == "sv-grid":
        from writer_scenario_layout import samples as grid_samples
        yield from grid_samples(partial)
        return
    if split == "cash-operands":
        from writer_amount_ledger import samples as money_samples
        yield from money_samples(partial)
        return
    if split == "amount-wigs":
        from writer_amount_wigs import samples as wig_samples
        yield from wig_samples(partial)
        return
    if split == "allocation-definition":
        from writer_allocation_definition import samples as definition_samples
        yield from definition_samples(partial)
        return
    if split == "amount-wording":
        from writer_amount_transfer import samples as wording_samples
        yield from wording_samples(partial)
        return
    if split == "amount-targets":
        from writer_amount_score import samples as amount_samples
        yield from amount_samples(partial)
        return
    if split == "count-factorial":
        from writer_count_factorial import samples as count_samples
        yield from count_samples(partial)
        return
    if split == "scope-training":
        from writer_scope_score import samples as scope_samples
        yield from scope_samples(partial)
        return
    if split == "self-counts":
        from writer_self_counts import samples as self_count_samples
        yield from ((q, r, k) for q, r, k in self_count_samples(partial) if q["step"] == "net")
        return
    if split == "quantity-ledger":
        from writer_quantity_ledger import samples as ledger_samples
        yield from ledger_samples(partial)
        return
    if split == "quantity-history":
        from writer_quantity_history import samples as quantity_history
        yield from quantity_history(partial)
        return
    if split == "target-quantity":
        from writer_target_quantity_score import samples as quantity_samples
        yield from quantity_samples(partial)
        return
    if split == "independent-label-acquire":
        from writer_label_replication import DESIGN, ROOT
        from writer_onpolicy_score import samples as acquire_samples
        yield from acquire_samples("acquire", partial, root=ROOT, design=DESIGN)
        return
    if split == "independent-label-eval":
        from writer_label_score import samples as heldout_samples
        yield from heldout_samples(partial)
        return
    if split.startswith("repair-control-"):
        from writer_protection_repair_control import samples as repair_samples
        yield from repair_samples(split.removeprefix("repair-control-"), partial)
        return
    if split.startswith("order-seed-"):
        from writer_protection_seed_score import samples as seed_samples
        yield from seed_samples(split.removeprefix("order-seed-"), partial)
        return
    if split == "protection-svamp":
        from writer_protection_transfer import samples as transfer_samples
        yield from transfer_samples(partial)
        return
    if split.startswith("protection-"):
        from writer_protection_score import samples as protection_samples
        yield from protection_samples(split.removeprefix("protection-"), partial)
        return
    if split.startswith("opbanks-"):
        from writer_onpolicy_banks import samples as bank_samples
        yield from bank_samples(split.removeprefix("opbanks-"), partial)
        return
    if split.startswith("onpolicy-"):
        from writer_onpolicy_score import samples as onpolicy_samples
        yield from onpolicy_samples(split.removeprefix("onpolicy-"), partial)
        return
    if split == "fit-action":
        from writer_action_probe import samples as probe_samples
        yield from probe_samples(partial)
        return
    if split in ("later-action","dev-later-action"):
        from writer_action_later import samples as later_samples
        yield from later_samples(partial, "dev" if split=="dev-later-action" else "calibration")
        return
    if split.startswith("action-"):
        from writer_action_score import samples as action_samples
        yield from action_samples(split.removeprefix("action-"), partial)
        return
    if split == "warm-token":
        from writer_warm_intervention import samples as warm_token_samples
        yield from warm_token_samples(partial)
        return
    if split == "warm-calibration":
        from writer_warm_failures import samples as warm_samples
        yield from warm_samples(partial)
        return
    if split.startswith("poscf-"):
        from writer_fork_counterfactual import samples as intervention_samples
        yield from intervention_samples(split.removeprefix("poscf-"), partial)
        return
    if split == "position-train":
        from writer_fork_transfer import train_samples
        yield from train_samples(partial)
        return
    if split in ("position-new","position-prior"):
        from writer_fork_scores import samples as position_samples
        yield from position_samples(split.removeprefix("position-"), partial)
        return
    if split == "policy-fork":
        from writer_task_fork import samples as fork_samples

        yield from fork_samples(partial)
        return
    if split == "policy-train-native":
        from writer_task_divergence import examples as policy_native

        yield from policy_native(partial)
        return
    if split in ("task-fresh", "task-previous"):
        from writer_task_scores import samples as task_samples

        yield from task_samples(split.removeprefix("task-"), partial)
        return
    if split == "ridge-teacher-misses":
        from writer_ridge_data import native_examples

        for q,r,k,_gold in native_examples(partial):
            yield q,r,k
        return
    if split == "ridge-calibration":
        from writer_ridge_data import calibration_examples

        for q,r,k,_gold in calibration_examples():
            yield q,r,k
        return
    if split == "folded-ridge":
        from writer_ridge_scores import samples as ridge_samples

        yield from ridge_samples(partial)
        return
    if split in ("window-banks", "window-layers"):
        from writer_window_banks import samples as bank_samples

        yield from bank_samples(partial, by_layer=split=="window-layers")
        return
    if split == "online-pulse":
        from writer_online_pulse import samples as online_samples

        yield from online_samples(partial)
        return
    if split == "reasoning-memory":
        from writer_reasoning_memory import samples as memory_samples

        yield from memory_samples(partial)
        return
    if split in ("reasoning-handoff", "reasoning-pulse"):
        from writer_reasoning_handoff import samples as handoff_samples

        yield from handoff_samples(partial, pulse=split == "reasoning-pulse")
        return
    if split == "count-phase":
        from writer_count_phase import samples as phase_count_samples

        yield from phase_count_samples(partial)
        return
    if split == "count-select":
        from writer_count_select import samples as select_samples

        yield from select_samples(partial)
        return
    if split == "count-order":
        from writer_count_order import samples as order_samples

        yield from order_samples(partial)
        return
    if split == "math-transfer":
        from writer_math_transfer import samples as transfer_samples

        yield from transfer_samples(partial)
        return
    if split == "gdn-components":
        from writer_gdn_component_study import samples as component_samples

        yield from component_samples(partial)
        return
    if split == "gdn-placement":
        from writer_gdn_placement import samples as placement_samples

        yield from placement_samples(partial)
        return
    design = RUN / (
        "component-design.json" if split.startswith("component-") else "design.json"
    )
    if split in ("retention-dev", "retention-long", "ffnsource-repl", "ffnsource-long"):
        design = RUN / "retention-design.json"
    if split == "bank-recovery":
        design = RUN / "bank-recovery-design.json"
    coverage_hashes = {}
    if split == "coverage-dev":
        design = RUN / "coverage-design.json"
        for arm in ARMS[split][2:]:
            path = RUN / arm / "writer.safetensors"
            if path.exists():
                coverage_hashes[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    panel = {
        "native-dev": "confirm",
        "retention-long": "retention-dev",
        "ffnsource-repl": "retention-dev",
        "ffnsource-long": "retention-dev",
        "phase-dev": "confirm",
        "joint-dev": "confirm",
        "value-math": "diagnostic",
        "sublayer-dev": "diagnostic",
        "ffnsource-dev": "diagnostic",
    }.get(split, split)
    checkpoint = (
        read(RUN / "target23" / "component-swap-text.json")["checkpoint_sha256"]
        if split == "joint-dev"
        else None
    )
    for q in read(design)[panel]:
        for arm in ARMS[split]:
            base = RUN / split
            if split == "bank-recovery" and arm in ("W0", "W8"):
                short = RUN / "retention-dev"
                base = (
                    short
                    if read(short / arm / f"{q['id']}.json")["eos"]
                    else RUN / "retention-long"
                )
            if split in ("diagnostic", "value-math") and arm == "W8":
                base = PRIOR / "test"
            if split == "phase-dev" and arm in ("W0", "W8"):
                base = RUN / ("native-dev" if arm == "W0" else "confirm")
            if split == "ffnsource-repl" and arm != "ffn19-full":
                base = RUN / "retention-dev"
            if split == "ffnsource-dev" and arm.startswith("mid19-"):
                base = RUN / "sublayer-dev"
            if split in ("sublayer-dev", "ffnsource-dev") and arm in (
                "W0",
                "W11",
                "W8",
            ):
                base = PRIOR / "test"
            if split == "joint-dev" and arm in ("k23", "v23"):
                base = RUN / "component-dev"
            if split in ("native-dev", "component-dev", "joint-dev") and arm in (
                "W8",
                "target23",
            ):
                base = RUN / "confirm"
            shorter = {}
            if split in ("retention-long", "ffnsource-long"):
                short_split = (
                    "ffnsource-repl" if arm == "ffn19-full" else "retention-dev"
                )
                shorter = read(RUN / short_split / arm / f"{q['id']}.json")
                if shorter["eos"]:
                    base = RUN / short_split
                elif split == "ffnsource-long" and arm != "ffn19-full":
                    base = RUN / "retention-long"
            f = base / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            row = read(f)
            if split == "bank-recovery":
                assert row["site"] == q["site"] and (row["eos"] or row["steps"] == 2048)
                if arm.startswith("own-"):
                    from writer_bank_recovery import mapping

                    assert {
                        int(k): v for k, v in row["bank_sources"].items()
                    } == mapping(arm)
            if split == "coverage-dev":
                assert row["site"] == q["site"] and row["mode"] == "own"
                assert row["steps"] <= 2048 and (row["eos"] or row["steps"] == 2048)
                if arm in ARMS[split][2:]:
                    assert row["writer_sha256"] == coverage_hashes[arm]
            if split in ("retention-long", "ffnsource-long") and not shorter["eos"]:
                assert (
                    row["verified_prefix_sha256"] == shorter["generated_ids_sha256"]
                    and row["verified_prefix_tokens"] == 1024
                )
            if split == "joint-dev" and arm in ("joint-k", "joint-v"):
                assert (
                    row["joint_checkpoint_sha256"] == checkpoint
                    and row["site"] == q["site"]
                )
            assert (
                row["id"] == q["id"]
                and row["arm"] == arm
                and row["depth"] == 24
                and tuple(row["sources"])
                == {
                    "W0": (),
                    "own-gdn": (16, 17, 18, 19, 20, 21, 22),
                    "own-kv": (16, 17, 18, 19, 20, 23),
                    "ffn19-full": (16, 17, 18, 19, "FFN19"),
                    "ffn19-skip": (16, 17, 18, 19, "FFN19"),
                    "native-decode": (),
                    "W11": (16, 17, 18, 19),
                    "mid19-full": (16, 17, 18, 19, 19.5),
                    "mid19-skip": (16, 17, 18, 19, 19.5),
                }.get(arm, W8)
            )
            if arm in ("native-prompt", "native-decode"):
                assert tuple(row["prefill_sources"]) == (
                    () if arm == "native-prompt" else W8
                )
                assert (
                    tuple(row["decode_sources"]) == tuple(row["sources"])
                    and row["phase_checks"]["cache_and_logits_exact"]
                )
            if arm.startswith("ffn19-"):
                assert (
                    row["attention19_reader"] == (arm == "ffn19-full")
                    and row["ffnsource_checks"]["cache_and_restoration_exact"]
                )
            if arm.startswith("mid19-"):
                assert (
                    row["ffn19"] == (arm == "mid19-full")
                    and row["sublayer_checks"]["cache_exact"]
                )
            if split in ("native-dev", "retention-dev", "retention-long"):
                assert row["mode"] == "own" and row["site"] == q["site"]
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in row["gpu"]
            namespace = (
                "qwen-retention-train"
                if split
                in (
                    "bank-recovery",
                    "coverage-dev",
                    "retention-dev",
                    "retention-long",
                    "ffnsource-repl",
                    "ffnsource-long",
                )
                else "qwen-test"
            )
            yield q, row, answer_key(f"{namespace}-{q['id']}", row["text"])


def blind_readings():
    readings = {}
    for folder in (PRIOR / "readings", RUN / "readings"):
        for f in folder.glob("*-output.jsonl"):
            original = {
                r["id"]: r["output"]
                for r in jsonlines(f.with_name(f.name.replace("-output", "-input")))
            }
            rows = jsonlines(f)
            assert len(rows) == len(original) and {r["id"] for r in rows} == set(
                original
            )
            for r in rows:
                readings[r["id"]] = checked_reading(r, original[r["id"]])
    corrections = RUN / "readings" / "adjudicated.jsonl"
    if corrections.exists():
        for r in jsonlines(corrections):
            assert (
                r["id"] in readings and r["evidence"] == readings[r["id"]]["evidence"]
            )
            readings[r["id"]] = checked_reading(r, r["evidence"])
    return readings


def review(split, batch):
    folder = RUN / "readings"
    folder.mkdir(exist_ok=True)
    assigned = {
        r["id"]
        for packets in (folder, PRIOR / "readings")
        for p in packets.glob("*-input.jsonl")
        for r in jsonlines(p)
    }
    pending = {}
    for q, r, k in samples(split, True):
        if k not in assigned and not extract(r):
            pending[k] = {"id": k, "question": q["question"], "output": r["text"]}
    for i, who in enumerate(("answers", "math", "text")):
        keys = sorted(pending)[i::3]
        if keys:
            target = folder / f"{batch}-{who}-input.jsonl"
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            try:
                with temporary.open("x") as f:
                    for k in keys:
                        print(json.dumps(pending[k], ensure_ascii=False), file=f)
                # Publish the complete input packet exclusively before readers can open it.
                os.link(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
    print("new blind readings", len(pending))


def score(split):
    gold_path = {
        "position-new": RUN / "fork-position/new-gold.json",
        "position-prior": RUN / "task-policy/fresh-gold.json",
        "task-fresh": RUN / "task-policy/fresh-gold.json",
        "task-previous": RUN / "online-pulse-gold.json",
        "folded-ridge": RUN / "online-pulse-gold.json",
        "window-layers": RUN / "reasoning-handoff-gold.json",
        "window-banks": RUN / "reasoning-handoff-gold.json",
        "online-pulse": RUN / "online-pulse-gold.json",
        "reasoning-memory": RUN / "reasoning-handoff-gold.json",
        "reasoning-pulse": RUN / "reasoning-handoff-gold.json",
        "reasoning-handoff": RUN / "reasoning-handoff-gold.json",
        "count-phase": RUN / "count-phase-gold.json",
        "count-select": RUN / "count-select-gold.json",
        "count-order": RUN / "count-order-gold.json",
        "math-transfer": RUN / "math-transfer-gold.json",
        "gdn-components": RUN / "coverage-gold.json",
        "gdn-placement": RUN / "gdn-placement-gold.json",
        "bank-recovery": RUN / "retention-gold.json",
        "coverage-dev": RUN / "coverage-gold.json",
        "diagnostic": PRIOR / "gold.json",
        "sublayer-dev": PRIOR / "gold.json",
        "ffnsource-dev": PRIOR / "gold.json",
        "value-math": PRIOR / "gold.json",
        "component-test": RUN / "component-gold.json",
        "retention-dev": RUN / "retention-gold.json",
        "retention-long": RUN / "retention-gold.json",
        "ffnsource-repl": RUN / "retention-gold.json",
        "ffnsource-long": RUN / "retention-gold.json",
    }.get(split, RUN / "gold.json")
    gold = read(gold_path)
    blind = blind_readings()
    results = {}
    for q, r, k in samples(split):
        a = blind.get(k) or extract(r)
        if a is None:
            raise ValueError(f"Missing blind reading {k}")
        g = gold[
            (
                "test/"
                if split
                in ("diagnostic", "value-math", "sublayer-dev", "ffnsource-dev")
                else ""
            )
            + str(q["id"])
        ]
        results.setdefault(r["arm"], {})[q["id"]] = {
            "answer": a["answer"],
            "gold": g,
            "correct": a["answer"] is not None and Fraction(a["answer"]) == Fraction(g),
            "key": k,
            "evidence": a["evidence"],
            "tokens": r["steps"] - int(r["eos"]),
            "eos": r["eos"],
            "gpu": r["gpu"],
        }
    if split in ("position-new","position-prior"):
        from writer_fork_scores import summarize as position_summary
        position_summary(split.removeprefix("position-"), results)
        return
    if split in ("task-fresh", "task-previous"):
        from writer_task_scores import summarize as task_summary

        task_summary(split.removeprefix("task-"),results)
        return
    if split == "folded-ridge":
        from writer_ridge_scores import summarize as summarize_ridge

        summarize_ridge(results)
        return
    if split == "window-layers":
        from writer_window_banks import summarize_layers

        summarize_layers(results)
        return
    if split == "window-banks":
        from writer_window_banks import summarize as summarize_banks

        summarize_banks(results)
        return
    if split == "online-pulse":
        from writer_online_pulse import summarize as summarize_online

        summarize_online(results)
        return
    if split == "reasoning-memory":
        from writer_reasoning_memory import summarize as summarize_memory

        summarize_memory(results)
        return
    if split == "reasoning-pulse":
        from writer_reasoning_handoff import summarize_pulse

        summarize_pulse(results)
        return
    if split == "reasoning-handoff":
        from writer_reasoning_handoff import summarize as summarize_handoff

        summarize_handoff(results)
        return
    if split == "count-phase":
        from writer_count_phase import summarize as summarize_count_phase

        summarize_count_phase(results)
        return
    if split == "count-select":
        from writer_count_select import summarize as summarize_select

        summarize_select(results)
        return
    if split == "count-order":
        from writer_count_order import summarize as summarize_order

        summarize_order(results)
        return
    if split == "math-transfer":
        from writer_math_transfer import summarize as summarize_transfer

        summarize_transfer(results)
        return
    if split == "gdn-components":
        from writer_gdn_component_study import summarize as summarize_components

        summarize_components(results)
        return
    if split == "gdn-placement":
        from writer_gdn_placement import summarize

        summarize(results)
        return
    stats = {}
    for arm, rows in results.items():
        v = list(rows.values())
        stats[arm] = {
            "n": len(v),
            "correct": sum(r["correct"] for r in v),
            "unresolved": sum(r["answer"] is None for r in v),
            "truncated": sum(not r["eos"] for r in v),
            "mean_tokens": mean(r["tokens"] for r in v),
            "median_tokens": median(r["tokens"] for r in v),
        }
    pairs = {}
    comparisons = {
        "bank-recovery": [("own-gdn", "W8"), ("own-kv", "W8"), ("own-gdn", "own-kv")],
        "coverage-dev": [
            ("spread-targets", "early-targets"),
            ("spread-targets", "W8"),
            ("early-targets", "W8"),
            ("target23", "W8"),
            ("spread-targets", "target23"),
            ("early-targets", "target23"),
            ("W8", "W0"),
        ],
        "diagnostic": [("oracle", "W8")],
        "ffnsource-long": [
            ("ffn19-full", "W8"),
            ("ffn19-full", "W0"),
            ("ffn19-full", "target23"),
        ],
        "ffnsource-repl": [
            ("ffn19-full", "W8"),
            ("ffn19-full", "W0"),
            ("ffn19-full", "target23"),
        ],
        "ffnsource-dev": [
            ("ffn19-full", "W8"),
            ("ffn19-full", "mid19-full"),
            ("ffn19-skip", "ffn19-full"),
            ("ffn19-skip", "W8"),
            ("ffn19-skip", "mid19-skip"),
            ("ffn19-skip", "W0"),
        ],
        "phase-dev": [
            ("native-prompt", "W8"),
            ("native-decode", "W8"),
            ("native-prompt", "W0"),
            ("native-decode", "W0"),
            ("native-prompt", "native-decode"),
        ],
        "sublayer-dev": [
            ("mid19-full", "W11"),
            ("mid19-full", "W8"),
            ("mid19-skip", "mid19-full"),
            ("mid19-skip", "W8"),
            ("mid19-skip", "W0"),
        ],
        "confirm": [("target23", "W8"), ("multi", "W8"), ("target23", "multi")],
        "component-dev": [
            ("v23", "W8"),
            ("k23", "W8"),
            ("v23", "k23"),
            ("v23", "target23"),
        ],
        "component-test": [("v23", "W8")],
        "native-dev": [("target23", "W8"), ("W8", "W0"), ("target23", "W0")],
        "retention-dev": [("target23", "W8"), ("W8", "W0"), ("target23", "W0")],
        "retention-long": [("target23", "W8"), ("W8", "W0"), ("target23", "W0")],
        "joint-dev": [
            ("target23", "k23"),
            ("target23", "v23"),
            ("target23", "W8"),
            ("joint-k", "W8"),
            ("joint-v", "W8"),
            ("target23", "joint-k"),
            ("target23", "joint-v"),
            ("joint-v", "joint-k"),
            ("joint-v", "v23"),
            ("joint-k", "k23"),
        ],
        "value-math": [
            ("v-own23", "W8"),
            ("v-plus-ffn22", "W8"),
            ("v-omit-ffn22", "v-own23"),
            ("v-plus-ffn22", "v-omit-ffn22"),
        ],
    }[split]
    for a, b in comparisons:
        left, right = results[a], results[b]
        assert left.keys() == right.keys()
        pairs[a + " vs " + b] = {
            **math_pair(left, right),
            "gained_ids": [
                i for i in left if left[i]["correct"] and not right[i]["correct"]
            ],
            "lost_ids": [
                i for i in left if right[i]["correct"] and not left[i]["correct"]
            ],
            "new_truncations": sum(
                not left[i]["eos"] and right[i]["eos"] for i in left
            ),
            "resolved_truncations": sum(
                left[i]["eos"] and not right[i]["eos"] for i in left
            ),
        }
    if split in ("diagnostic", "value-math"):
        previous = read(PRIOR / "report.json")["math_rows"]["W8"]
        assert all(
            v["correct"] == previous[str(i)]["correct"]
            for i, v in results["W8"].items()
        )
    report = {"stats": stats, "pairs": pairs, "rows": results}
    if split == "bank-recovery":
        panel = read(RUN / "bank-recovery-design.json")["bank-recovery"]
        groups = {}
        for q in panel:
            i = q["id"]
            assert (
                results["W0"][i]["correct"] == q["w0_correct"]
                and results["W8"][i]["correct"] == q["w8_correct"]
            )
            name = ("native_right" if q["w0_correct"] else "native_wrong") + (
                "_w8_right" if q["w8_correct"] else "_w8_wrong"
            )
            groups.setdefault(name, []).append(i)
        report["outcome_strata"] = {
            name: {
                "n": len(ids),
                "correct": {
                    a: sum(r[i]["correct"] for i in ids) for a, r in results.items()
                },
                "gdn_vs_kv": math_pair(results["own-gdn"], results["own-kv"], ids),
                "only_gdn_correct_ids": [
                    i
                    for i in ids
                    if results["own-gdn"][i]["correct"]
                    and not results["own-kv"][i]["correct"]
                ],
                "only_kv_correct_ids": [
                    i
                    for i in ids
                    if results["own-kv"][i]["correct"]
                    and not results["own-gdn"][i]["correct"]
                ],
            }
            for name, ids in groups.items()
        }
    if split == "coverage-dev":
        lengths = read(RUN / "coverage-lengths.json")
        native = results["W0"]
        assert len(native) == len(lengths) == 512
        strata = {
            "within_original_training_cutoff": [
                i for i in native if lengths[str(i)] <= 192
            ],
            "beyond_original_training_cutoff": [
                i for i in native if lengths[str(i)] > 192
            ],
            "native_correct": [i for i, r in native.items() if r["correct"]],
            "native_incorrect": [i for i, r in native.items() if not r["correct"]],
        }
        report["exploratory_strata"] = {
            name: {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("spread-targets", "early-targets"),
                    ("spread-targets", "W8"),
                    ("early-targets", "W8"),
                    ("target23", "W8"),
                )
            }
            for name, ids in strata.items()
        }
    if split == "phase-dev":
        old = read(RUN / "native-dev-scores.json")["rows"]
        for arm in ("W0", "W8"):
            assert {str(i): r for i, r in results[arm].items()} == old[arm]
        first = [
            r
            for site in ("local", "diamond", "x570")
            for r in read(RUN / f"phase-prefill-{site}.json")["rows"]
        ]
        assert len(first) == 192 and {r["id"] for r in first} == set(results["W0"])
        splits = {
            "same_first_token": [r["id"] for r in first if r["W0"] == r["W8"]],
            "different_first_token": [r["id"] for r in first if r["W0"] != r["W8"]],
            "native_correct": [i for i, r in results["W0"].items() if r["correct"]],
            "native_incorrect": [
                i for i, r in results["W0"].items() if not r["correct"]
            ],
        }
        report["phase_groups"] = {
            k: {
                "ids": ids,
                "n": len(ids),
                "pairs": {
                    a + " vs " + b: math_pair(results[a], results[b], ids)
                    for a, b in (
                        ("native-prompt", "W8"),
                        ("native-decode", "W0"),
                        ("native-decode", "W8"),
                    )
                }
                if ids
                else {},
            }
            for k, ids in splits.items()
        }
    if split == "native-dev":
        prior = read(RUN / "joint-dev-scores.json")["rows"]
        for arm in ("W8", "target23"):
            assert {str(i): r for i, r in results[arm].items()} == prior[arm]
    if split in ("native-dev", "retention-dev", "retention-long"):
        assert len(results["W0"]) == (192 if split == "native-dev" else 512)
        strata = {}
        w8, joint = results["W8"], results["target23"]
        for correct in (True, False):
            ids = sorted(
                i for i, row in results["W0"].items() if row["correct"] == correct
            )
            gained = [i for i in ids if joint[i]["correct"] and not w8[i]["correct"]]
            lost = [i for i in ids if w8[i]["correct"] and not joint[i]["correct"]]
            stats_by_native = math_pair(joint, w8, ids)
            strata["native_correct" if correct else "native_incorrect"] = {
                **stats_by_native,
                "w8_wrong_count": len(ids) - stats_by_native["right_correct"],
                "w8_correct_count": stats_by_native["right_correct"],
                "gained_ids": gained,
                "lost_ids": lost,
                "ids": ids,
            }
        total = pairs["target23 vs W8"]
        assert all(
            sum(x[k] for x in strata.values()) == total[k]
            for k in ("n", "wins", "losses")
        )
        report["joint_vs_W8_by_native_answer"] = strata
        wrong = [
            i
            for i, r in results["W0"].items()
            if not r["correct"] and r["answer"] is not None
        ]
        matches = {
            arm: {
                i: {
                    "correct": (
                        rows[i]["answer"] is not None
                        and Fraction(rows[i]["answer"])
                        == Fraction(results["W0"][i]["answer"])
                    )
                }
                for i in wrong
            }
            for arm, rows in (("W8", w8), ("target23", joint))
        }
        if wrong:
            report["matches_native_wrong_number"] = math_pair(
                matches["target23"], matches["W8"]
            )
            report["matches_native_wrong_number"]["lost_to_native_number_ids"] = [
                i
                for i in wrong
                if w8[i]["correct"]
                and not joint[i]["correct"]
                and matches["target23"][i]["correct"]
            ]
        for group in strata.values():
            group["gains_with_truncated_W8"] = sum(
                not w8[i]["eos"] for i in group["gained_ids"]
            )
            group["losses_with_truncated_joint"] = sum(
                not joint[i]["eos"] for i in group["lost_ids"]
            )

    if split in ("ffnsource-repl", "ffnsource-long"):
        report["native_strata"] = {
            name: math_pair(
                results["ffn19-full"],
                results["W8"],
                [i for i, r in results["W0"].items() if r["correct"] == flag],
            )
            for name, flag in (("native_correct", True), ("native_incorrect", False))
        }
    if split == "retention-long":
        short = {
            a: {int(i): r for i, r in v.items()}
            for a, v in read(RUN / "retention-dev-scores.json")["rows"].items()
        }
        report["length_effect"] = {}
        for a, rows in results.items():
            assert all(row == rows[i] for i, row in short[a].items() if row["eos"])
            report["length_effect"][a] = {
                **math_pair(rows, short[a]),
                "extended": sum(not r["eos"] for r in short[a].values()),
                "now_terminated": sum(
                    not r["eos"] and rows[i]["eos"] for i, r in short[a].items()
                ),
            }
        report["fixed_1024_native_strata"] = {
            name: math_pair(
                results["target23"],
                results["W8"],
                [i for i, r in short["W0"].items() if r["correct"] == flag],
            )
            for name, flag in (("native_correct", True), ("native_incorrect", False))
        }
    if split == "joint-dev":
        prior = read(RUN / "component-dev-scores.json")
        for arm in ("W8", "target23", "k23", "v23"):
            assert {str(i): r for i, r in results[arm].items()} == prior["rows"][arm]
        order = ["W8", "joint-k", "joint-v", "target23"]
        question_ids = sorted(results["W8"])
        assert len(question_ids) == 192 and all(
            set(results[a]) == set(question_ids) for a in order
        )
        flags = np.array(
            [[int(results[a][i]["correct"]) for a in order] for i in question_ids]
        )
        contrast = flags[:, 3] - flags[:, 1] - flags[:, 2] + flags[:, 0]
        draws = (
            np.random.default_rng(271178)
            .choice(contrast, (20000, len(contrast)), replace=True)
            .mean(1)
        )
        report["interaction"] = {
            "order": order,
            "contrast": "accuracy(K*,V*) - accuracy(K*,V0) - accuracy(K0,V*) + accuracy(K0,V0)",
            "delta": float(contrast.mean()),
            "paired_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "question_patterns": dict(
                sorted(Counter("".join(map(str, row)) for row in flags).items())
            ),
        }
    save(RUN / f"{split}-scores.json", report)
    print(stats, {k: (v["wins"], v["losses"]) for k, v in pairs.items()})


def report():
    diagnostic = read(RUN / "diagnostic-scores.json")
    final = read(RUN / "confirm-scores.json")
    kv = read(RUN / "text-kv.json")
    split = read(RUN / "text-components.json")
    study = read(RUN / "design.json")
    assert len(study["diagnostic"]) == 96 and len(study["confirm"]) == 192
    assert len({q["id"] for k in ("diagnostic", "confirm") for q in study[k]}) == 288
    prior = read(PRIOR / "placement-text.json")["test"]["W8"]
    assert [(r["id"], r["match"]) for r in prior] == [
        (r["id"], r["match"]) for r in kv["rows"]["W8"]
    ]
    budgets = {a: read(RUN / a / "training.json") for a in ("target23", "multi")}
    trained_text = {a: read(RUN / a / "text.json") for a in budgets}
    for field in ("data_sha256", "steps", "positions", "gpu", "sources", "depth"):
        assert budgets["target23"][field] == budgets["multi"][field]
    assert [budgets[a]["parameters"] for a in budgets] == [2097152, 54919168]
    assert all(v["n"] == 192 for v in final["stats"].values())
    assert all(v["n"] == 96 for v in diagnostic["stats"].values())
    save(
        RUN / "report.json",
        {
            "diagnostic": {
                "math": diagnostic["stats"],
                "pairs": diagnostic["pairs"],
                "text": {**kv["summary"], **split["summary"]},
                "text_pairs": {**kv["paired_vs_W8"], **split["paired_vs_W8"]},
            },
            "confirmation": {
                "math": final["stats"],
                "pairs": final["pairs"],
                "text": {
                    "W8": kv["summary"]["W8"],
                    **{a: v["summary"] for a, v in trained_text.items()},
                },
            },
            "training": budgets,
            "checks": [
                read(RUN / f"check-{s}.json") for s in ("local", "diamond", "x570")
            ],
            "test_protocol": "Question is the independent unit. Text is the same 96 WikiText passages used for diagnosis. Math confirmation is separately locked and fresh.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["score", "review", "report"])
    p.add_argument("split", choices=list(ARMS), nargs="?")
    p.add_argument("--batch", default="batch")
    a = p.parse_args()
    if a.action == "report":
        report()
    elif a.split is None:
        p.error("A split is required for scoring or review")
    elif a.action == "score":
        score(a.split)
    else:
        review(a.split, a.batch)
