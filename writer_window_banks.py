"""Isolate Attention KV and GDN cache effects after one fixed-text native Writer window."""

import argparse
import copy
import fcntl
import hashlib
from contextlib import ExitStack

import torch

from answer_recovery import answer_key
from writer_bridge import cache_fields
from writer_followup import greedy_decode, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import load
from writer_reasoning_handoff import DESIGN, digest
from writer_reasoning_handoff import SPLIT as HANDOFF
from writer_reasoning_memory import SPLIT as MEMORY
from writer_trial import conditional

SPLIT = "window-banks"
ARMS = ("W8", "kv", "gdn", "write-only")
LAYER_SPLIT = "window-layers"
NEW_MASKS = {"gdn21": {21}, "gdn22": {22}, "gdn21-kv": {21, 23}, "gdn22-kv": {22, 23}}
CELLS = ("W8", "gdn21", "gdn22", "gdn", "kv", "gdn21-kv", "gdn22-kv", "write-only")


def prepare():
    panel = read(DESIGN)["panel"]
    controls = [
        min((q for q in panel if q["site"] == s), key=lambda q: q["archived_steps"])[
            "id"
        ]
        for s in ("local", "diamond", "x570")
    ]
    save(
        RUN / (SPLIT + "-design.json"),
        {
            "panel_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
            "controls": controls,
            "arms": ARMS,
            "protocol": "Use the fixed W8 tokens throughout the first calculation line. Fork the identical W8 cache immediately before the line. Advance one fork with native writes and one with W8 writes on the same tokens. At the boundary copy only the KV or only the convolution and recurrent tensor family, then freely continue with W8. All/none additional implementation controls on one question per device family must recover the existing write-only/W8 output digests. Retain all 126 preselected source questions. Conditional per-stratum final numeric accuracy and paired outcomes; bank-specific changes are descriptive.",
        },
    )


def transplant(receiver, donor, arm):
    left, right = dict(cache_fields(receiver)), dict(cache_fields(donor))
    assert left.keys() == right.keys()
    changed = []
    untouched = {}
    for (layer, field), target in left.items():
        source = right[layer, field]
        assert target.shape == source.shape and target.dtype == source.dtype
        if torch.equal(target, source):
            continue
        changed.append((layer, field))
        family = "kv" if field in ("keys", "values") else "gdn"
        assert field in ("keys", "values", "conv_states", "recurrent_states")
        if arm in (family, "all") or layer in NEW_MASKS.get(arm, ()):
            target.copy_(source)
            assert torch.equal(target, source)
        else:
            untouched[layer, field] = target.clone()
    assert all(torch.equal(left[k], v) for k, v in untouched.items())
    return changed


def generate_banks(model, tok, row, arm):
    start, end = row["before"], row["after"]
    index = 0
    donor = None
    changed = None
    with ExitStack() as stack:
        stack.enter_context(route(model, W8, 24))

        def step(ids, cache):
            nonlocal index, donor, changed
            if index == start:
                donor = copy.deepcopy(cache)
            if start <= index < end:
                stack.close()
                donor = conditional(model, ids, donor).past_key_values
                stack.enter_context(route(model, W8, 24))
            if index == end:
                changed = transplant(cache, donor, arm)
                donor = None
            index += 1
            return conditional(model, ids, cache)

        raw = greedy_decode(
            model,
            tok,
            row,
            step,
            max_new_tokens=2048,
            forced_prefix=row["prefix"],
            expected_prefix=(end, digest(row["prefix"])),
        )
    assert changed is not None
    return {**raw, "arm": arm, "depth": 24, "changed_before_swap": changed}


def worker(site, by_layer=False):
    model, tok = load()
    controls = read(RUN / (SPLIT + "-design.json"))["controls"]
    for q in read(DESIGN)["panel"]:
        if q["site"] != site:
            continue
        for arm in (
            tuple(NEW_MASKS)
            if by_layer
            else (
                ("all", "none", "kv", "gdn") if q["id"] in controls else ("kv", "gdn")
            )
        ):
            f = RUN / (LAYER_SPLIT if by_layer else SPLIT) / arm / f"{q['id']}.json"
            if f.exists():
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not f.exists():
                    save(f, {**generate_banks(model, tok, q, arm), "site": site})


def samples(partial, by_layer=False):
    for q in read(DESIGN)["panel"]:
        for a in CELLS if by_layer else ARMS:
            split = (
                LAYER_SPLIT
                if a in NEW_MASKS
                else {"W8": HANDOFF, "write-only": MEMORY}.get(a, SPLIT)
            )
            f = RUN / split / a / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (r["id"], r["site"], r["arm"], r["depth"]) == (
                q["id"],
                q["site"],
                a,
                24,
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            if a != "W8":
                assert (r["verified_prefix_tokens"], r["verified_prefix_sha256"]) == (
                    q["after"],
                    digest(q["prefix"]),
                )
            if a in NEW_MASKS:
                changed = {(n, k) for n, k in r["changed_before_swap"]}
                assert changed == {
                    (n, k)
                    for n in (21, 22)
                    for k in ("conv_states", "recurrent_states")
                } | {(23, "keys"), (23, "values")}
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def summarize(results):
    from collections import Counter

    from writer_followup_score import math_pair

    spec = read(RUN / (SPLIT + "-design.json"))
    assert spec["panel_sha256"] == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    for i in spec["controls"]:
        for arm, other, parent in (
            ("all", "write-only", MEMORY),
            ("none", "W8", HANDOFF),
        ):
            r = read(RUN / SPLIT / arm / f"{i}.json")
            ref = read(RUN / parent / other / f"{i}.json")
            assert all(
                r[k] == ref[k] for k in ("generated_ids_sha256", "steps", "eos", "text")
            )
    totals = {}
    changed = Counter()
    for group in ("recover", "preserve"):
        ids = [q["id"] for q in read(DESIGN)["panel"] if q["group"] == group]
        for i in ids:
            ks, gs = [
                read(RUN / SPLIT / a / f"{i}.json")["changed_before_swap"]
                for a in ("kv", "gdn")
            ]
            assert ks == gs
            changed.update(f"{layer}/{field}" for layer, field in ks)
        totals[group] = {
            "n": len(ids),
            "correct": {
                a: sum(v[i]["correct"] for i in ids) for a, v in results.items()
            },
            "pairs": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("kv", "W8"),
                    ("gdn", "W8"),
                    ("kv", "gdn"),
                    ("write-only", "gdn"),
                    ("write-only", "kv"),
                )
            },
            "changed_answers": {
                a: [
                    i
                    for i in ids
                    if results[a][i]["correct"] != results["W8"][i]["correct"]
                ]
                for a in ("kv", "gdn", "write-only")
            },
        }
        outcomes = totals[group]["changed_answers"]
        both_changed = set(outcomes["write-only"])
        kv, gdn = set(outcomes["kv"]), set(outcomes["gdn"])
        totals[group]["among_combined_changes"] = {
            "kv_alone_only": sorted((both_changed & kv) - gdn),
            "gdn_alone_only": sorted((both_changed & gdn) - kv),
            "either_alone": sorted(both_changed & kv & gdn),
            "neither_alone": sorted(both_changed - kv - gdn),
        }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "groups": totals,
            "changed_field_counts": changed,
            "exact_all_none_controls": 2 * len(spec["controls"]),
            "rows": results,
        },
    )


def prepare_layers():
    save(
        RUN / (LAYER_SPLIT + "-design.json"),
        {
            "panel_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
            "new_masks": {a: sorted(v) for a, v in NEW_MASKS.items()},
            "cells_by_bitmask": CELLS,
            "protocol": "Complete the 2^3 factorial of native-layer cache transplants at the first calculation boundary, on the original 67 recover and 59 preserve cases. Bits 0,1,2 select GDN21, GDN22, Attention23 respectively. Each GDN moves both convolution and recurrent state. Every cell has the same W8 written prefix, hardware and 24-layer W8 free continuation. Primary paired single-bank 21 vs 22 in each stratum with two-comparison adjusted bootstrap intervals. Secondary signed factorial contrasts averaged over unspecified banks; simultaneous intervals across all 14 stratum/contrast combinations.",
        },
    )


def summarize_layers(results):
    import numpy as np

    from writer_followup_score import math_pair

    spec = read(RUN / (LAYER_SPLIT + "-design.json"))
    assert spec["panel_sha256"] == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    groups = {}
    for group in ("recover", "preserve"):
        ids = [q["id"] for q in read(DESIGN)["panel"] if q["group"] == group]
        hits = np.array(
            [[results[a][i]["correct"] for a in CELLS] for i in ids], dtype=float
        )
        # Sum the within-question contrasts, averaging over banks omitted from each contrast.
        masks = range(1, 8)
        weights = np.array(
            [
                [
                    (-1) ** ((m & ~cell).bit_count()) / 2 ** (3 - m.bit_count())
                    for m in masks
                ]
                for cell in range(8)
            ]
        )
        diff = hits @ weights
        rng = np.random.default_rng(27112821)
        indices = rng.integers(len(ids), size=(40000, len(ids)))
        pairs = math_pair(results["gdn21"], results["gdn22"], ids)
        pairs["two_strata_bootstrap95"] = np.quantile(
            (hits[:, 1] - hits[:, 2])[indices].mean(1), [0.0125, 0.9875]
        ).tolist()
        effects = {}
        for m in masks:
            label = " × ".join(
                ("GDN21", "GDN22", "KV23")[j] for j in range(3) if m & (1 << j)
            )
            effects[label] = {
                "contrast": float(diff[:, m - 1].mean()),
                "simultaneous95": np.quantile(
                    diff[:, m - 1][indices].mean(1), [0.025 / 14, 1 - 0.025 / 14]
                ).tolist(),
            }
        complete = hits[:, 3] != hits[:, 0]
        overlap = {}
        for a, b in ((False, False), (False, True), (True, False), (True, True)):
            take = (
                complete
                & ((hits[:, 1] != hits[:, 0]) == a)
                & ((hits[:, 2] != hits[:, 0]) == b)
            )
            overlap[f"GDN21={a},GDN22={b}"] = [
                i for i, x in zip(ids, take, strict=True) if x
            ]
        groups[group] = {
            "n": len(ids),
            "correct": dict(zip(CELLS, hits.sum(0).astype(int).tolist(), strict=True)),
            "single21_vs_single22": pairs,
            "among_two_gdn_changes": overlap,
            "factorial": effects,
        }
    save(RUN / (LAYER_SPLIT + "-scores.json"), {"groups": groups, "rows": results})


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    arg.add_argument("--by-layer", action="store_true")
    args = arg.parse_args()
    if args.action == "prepare":
        prepare_layers() if args.by_layer else prepare()
    else:
        worker(args.action, by_layer=args.by_layer)
