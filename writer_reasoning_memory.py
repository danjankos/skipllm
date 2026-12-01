"""Cross the tokens selected in a W8 calculation window with the Writer producing persistent memory."""

import argparse
import fcntl
import hashlib
from contextlib import ExitStack

from answer_recovery import answer_key
from writer_followup import greedy_decode, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import load
from writer_reasoning_handoff import DESIGN, PULSE, digest, window
from writer_reasoning_handoff import SPLIT as HANDOFF
from writer_trial import conditional

SPLIT = "reasoning-memory"
ARMS = ("W8", "write-only", "text-only", "pulse-line")


def prepare():
    save(
        RUN / (SPLIT + "-design.json"),
        {
            "panel_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
            "arms": ARMS,
            "protocol": "First calculation window factorial. Hold the W8 pre-window cache and tokens fixed. In-window tokens come from the W8 archive or the free native pulse. In-window history writes come from W8 or native. Force the designated tokens through the window; all suffixes run freely with W8 and carry the actual cache. Two diagonal arms are prior real free generations. Within each original stratum, compare write-only and text-only with W8 and the actual pulse; estimate the paired factorial interaction. Supports conditional reasoning about token versus persistent-memory effects on the fixed cases.",
        },
    )


def intervene(model, tok, row, arm, native):
    start, width = window(row, "pulse-line")
    end = start + width
    native_text = arm == "text-only"
    prefix = row["prefix"]
    if native_text:
        emitted = native["span_token_ids"]
        assert len(emitted) <= width
        if native["eos"] and native["steps"] <= end:
            # The chosen text includes EOS in the window, leaving no free suffix in either writes condition.
            assert len(emitted) == native["steps"] - 1 - start
            return {**native, "arm": arm, "forced_terminal": True}
        assert len(emitted) == width
        prefix = prefix[:start] + emitted
    assert len(prefix) == end
    index = 0
    with ExitStack() as stack:
        stack.enter_context(route(model, W8, 24))

        def step(ids, cache):
            nonlocal index
            if arm == "write-only":
                if index == start:
                    stack.close()
                if index == end:
                    stack.enter_context(route(model, W8, 24))
            index += 1
            return conditional(model, ids, cache)

        result = greedy_decode(
            model,
            tok,
            row,
            step,
            forced_prefix=prefix,
            expected_prefix=(end, digest(prefix)),
            max_new_tokens=2048,
        )
    return {**result, "arm": arm, "depth": 24, "forced_terminal": False}


def worker(site):
    model, tok = load()
    for row in read(DESIGN)["panel"]:
        if row["site"] != site:
            continue
        i = row["id"]
        source = RUN / PULSE / "pulse-line" / f"{i}.json"
        for arm in ("write-only", "text-only"):
            path = RUN / SPLIT / arm / f"{i}.json"
            if path.exists() or (arm == "text-only" and not source.exists()):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".claim").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    raw = read(source) if arm == "text-only" else None
                    save(path, {**intervene(model, tok, row, arm, raw), "site": site})


def samples(partial):
    for q in read(DESIGN)["panel"]:
        i = q["id"]
        original = q["prefix"]
        for arm in ARMS:
            split = {"W8": HANDOFF, "pulse-line": PULSE}.get(arm, SPLIT)
            path = RUN / split / arm / f"{i}.json"
            if partial and not path.exists():
                continue
            raw = read(path)
            assert (raw["id"], raw["arm"], raw["site"], raw["depth"]) == (
                i,
                arm,
                q["site"],
                24,
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in raw["gpu"]
            assert 0 < raw["steps"] <= 2048 and (raw["eos"] or raw["steps"] == 2048)
            if arm == "write-only":
                assert raw["verified_prefix_tokens"] == len(original) and raw[
                    "verified_prefix_sha256"
                ] == digest(original)
            if arm == "text-only":
                pulse = read(RUN / PULSE / "pulse-line" / f"{i}.json")
                if raw["forced_terminal"]:
                    assert (
                        raw["generated_ids_sha256"] == pulse["generated_ids_sha256"]
                        and pulse["eos"]
                        and pulse["steps"] <= q["after"]
                    )
                else:
                    expected = original[: q["before"]] + pulse["span_token_ids"]
                    assert raw["verified_prefix_tokens"] == len(expected) == q[
                        "after"
                    ] and raw["verified_prefix_sha256"] == digest(expected)
            yield q, raw, answer_key(f"qwen-retention-train-{i}", raw["text"])


def summarize(results):
    import numpy as np

    from writer_followup_score import math_pair

    spec = read(RUN / (SPLIT + "-design.json"))
    assert spec["panel_sha256"] == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    permanent = read(RUN / (HANDOFF + "-scores.json"))["rows"]
    short = read(RUN / (PULSE + "-scores.json"))["rows"]
    groups = {}
    for g in ("recover", "preserve"):
        rows = [q for q in read(DESIGN)["panel"] if q["group"] == g]
        ids = [q["id"] for q in rows]
        vals = {
            a: np.array([results[a][i]["correct"] for i in ids], dtype=float)
            for a in ARMS
        }
        inter = vals["pulse-line"] - vals["write-only"] - vals["text-only"] + vals["W8"]
        draws = np.random.default_rng(27112803).choice(inter, (30000, len(ids))).mean(1)
        unchanged = []
        for q in rows:
            i = q["id"]
            pulse = read(RUN / PULSE / "pulse-line" / f"{i}.json")
            if pulse["span_token_ids"] == q["prefix"][q["before"] :]:
                unchanged.append(i)
                if read(RUN / HANDOFF / "W8" / f"{i}.json")["matches_archive"]:
                    for a, b in (("W8", "text-only"), ("pulse-line", "write-only")):
                        left = results[a][i]
                        right = results[b][i]
                        assert (
                            left["key"] == right["key"]
                            and left["correct"] == right["correct"]
                        )
        groups[g] = {
            "n": len(ids),
            "correct": {a: int(v.sum()) for a, v in vals.items()},
            "identical_window_tokens": len(unchanged),
            "identical_window_ids": unchanged,
            "identical_window_pulse_vs_w8": math_pair(
                results["pulse-line"], results["W8"], unchanged
            )
            if unchanged
            else None,
            "continuing_native_after_matched_window": {
                a + " vs " + b: math_pair(permanent[a], short[b], [str(i) for i in ids])
                for a, b in (
                    ("carry-before", "pulse-line"),
                    ("carry-after", "pulse-trailing"),
                )
            },
            "interaction": float(inter.mean()),
            "paired_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "pairs": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("write-only", "W8"),
                    ("text-only", "W8"),
                    ("pulse-line", "text-only"),
                    ("pulse-line", "write-only"),
                )
            },
        }
    save(RUN / (SPLIT + "-scores.json"), {"groups": groups, "rows": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        worker(args.action)
