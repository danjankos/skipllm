"""Free continuations before and after the first explicit numeric calculation in W8 output."""

import argparse
import fcntl
import hashlib
import random
import re
from contextlib import ExitStack

from transformers import AutoTokenizer

from answer_recovery import answer_key
from writer_followup import generate, greedy_decode, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import MODEL, load
from writer_trial import conditional

SPLIT = "reasoning-handoff"
DESIGN = RUN / (SPLIT + "-design.json")
ARMS = ("W8", "carry-before", "carry-after", "rebuild-before", "rebuild-after")
PULSE = "reasoning-pulse"
PULSE_ARMS = ("pulse-leading", "pulse-line", "pulse-trailing")
NUM = r"\d[\d,]*(?:\.\d+)?"
OP = r"(?:[+×÷*−-]|\\(?:times|div|cdot)\b|[xX])"
RATIO = rf"(?:{NUM}\s*/\s*{NUM}|\\(?:d?frac)\s*\{{\s*{NUM}\s*\}}\s*\{{\s*{NUM}\s*\}})"
OPERAND = rf"(?:{RATIO}|{NUM})"
CALC = re.compile(rf"{OPERAND}\s*{OP}\s*{OPERAND}|{RATIO}\s*(?:=|\\approx)")


def digest(ids):
    return hashlib.sha256(str(ids).encode()).hexdigest()


def calculation_lines(text):
    for line in re.finditer(r"[^\n]+", text):
        words = re.sub(r"\\(?:text|mathrm)\s*\{[^{}]*\}", " ", line[0])
        words = re.sub(r"\\?[$%]|\\[,;!]", " ", words)
        if CALC.search(words):
            yield line


def prepare():
    from writer_rollout_digits import archived_w8

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    source = read(RUN / "rollout-digit-design.json")["panel"]
    lookup = {}
    for split, name in (("retention-long", "retention"), ("coverage-dev", "coverage")):
        score = read(RUN / (split + "-scores.json"))["rows"]
        for q in read(RUN / (name + "-design.json"))[name + "-dev"]:
            lookup[q["id"]] = q, score["W8"][str(q["id"])]["gold"]
    panel, gold, missing = [], {}, []
    for example in source:
        if example["group"] == "recover" and not example["native_original_correct"]:
            continue
        i = example["id"]
        q, label = lookup[i]
        raw = archived_w8(example["split"], i)
        text = raw["text"]
        tokens = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert digest(tokens.input_ids) == raw["generated_ids_sha256"]
        line = next(calculation_lines(text), None)
        if not line:
            missing.append(i)
            continue
        start = line.start() + len(line[0]) - len(line[0].lstrip())
        end = line.start() + len(line[0].rstrip())
        before = sum(right <= start for _, right in tokens.offset_mapping)
        after = sum(left < end for left, _ in tokens.offset_mapping)
        assert 0 <= before < after < 2048
        panel.append(
            {
                **q,
                "group": example["group"],
                "source_split": example["split"],
                "before": before,
                "after": after,
                "prefix": tokens.input_ids[:after],
                "calculation_line": line[0].strip(),
                "archived_sha256": raw["generated_ids_sha256"],
                "archived_steps": raw["steps"],
                "archived_eos": raw["eos"],
            }
        )
        gold[str(i)] = label
    assert len(panel) + len(missing) == 126
    random.Random(27112801).shuffle(panel)
    design = {
        "panel": panel,
        "missing": missing,
        "arms": ARMS,
        "protocol": "Previously selected 67 W0-correct/W8-wrong and 59 W8-correct/W0-wrong questions. First physical line containing an explicit numeric binary operation or numeric fraction (LaTeX units ignored for detection). Compare immediately before vs after the whole line, snapping outwards to archived token boundaries. Carry uses W8 history memory up to the switch and native W0 thereafter; rebuild uses W0 to process the same W8 tokens. Prefix excluded from free choices but included in 2048-token budget and in final-answer extraction. Native switch starts when processing the last fixed token. W8 greedy replay control. Primary paired before/after effects by original stratum, carry route. Grouped development diagnosis.",
    }
    if (
        DESIGN.exists()
        and any((RUN / SPLIT).glob("*/*.json"))
        and read(DESIGN)["panel"] != panel
    ):
        raise ValueError("Frozen handoff panel changed")
    save(DESIGN, design)
    save(RUN / (SPLIT + "-gold.json"), gold)


def window(row, arm):
    mode, where = arm.split("-")
    width = row["after"] - row["before"]
    if mode == "pulse":
        cut = {
            "leading": row["before"] - width,
            "line": row["before"],
            "trailing": row["after"],
        }[where]
        return cut, width
    return row[where], None


def prepare_pulse():
    panel = read(DESIGN)["panel"]
    for row in panel:
        earliest, width = window(row, "pulse-leading")
        assert earliest >= 1 and row["after"] + width < row["archived_steps"] - int(
            row["archived_eos"]
        )
    save(
        RUN / (PULSE + "-design.json"),
        {
            "handoff_panel_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
            "arms": PULSE_ARMS,
            "primary": "Within each pre-existing recover/preserve stratum, paired gold-answer accuracy when allocating native writer steps to the original calculation line minus the mean of allocations immediately before/after. The three native windows have the same per-question token budget. Dates and lengths depend on the original W8 output; this is an oracle-timed diagnosis. W8 writes up to each switch and resumes after the pulse using the live cache; generated trajectories may diverge after the switch. All arms run 24 layers.",
        },
    )


def continuation(model, tok, row, arm):
    if arm == "W8":
        out = generate(model, tok, row, "W8", max_new_tokens=2048)
        return {
            **out,
            "matches_archive": out["generated_ids_sha256"] == row["archived_sha256"]
            and out["steps"] == row["archived_steps"]
            and out["eos"] == row["archived_eos"],
        }
    mode = arm.split("-")[0]
    cut, width = window(row, arm)
    prefix = row["prefix"][:cut]
    index = 0
    with ExitStack() as stack:
        if mode in ("carry", "pulse") and cut:
            stack.enter_context(route(model, W8, 24))

        def step(ids, cache):
            nonlocal index
            if mode in ("carry", "pulse") and index == cut:
                stack.close()
            if width is not None and index == cut + width:
                stack.enter_context(route(model, W8, 24))
            index += 1
            return conditional(model, ids, cache)

        result = greedy_decode(
            model,
            tok,
            row,
            step,
            max_new_tokens=2048,
            expected_prefix=(cut, digest(prefix)),
            forced_prefix=prefix,
            record_span=(cut, cut + width) if width is not None else None,
        )
    out = {**result, "arm": arm, "depth": 24, "mode": mode, "cut": cut}
    if width is not None:
        out.update(native_steps=min(width, index - cut), native_budget=width)
    return out


def worker(site, pulse=False):
    model, tok = load()
    for row in read(DESIGN)["panel"]:
        if row["site"] != site:
            continue
        for arm in PULSE_ARMS if pulse else ARMS:
            path = RUN / (PULSE if pulse else SPLIT) / arm / f"{row['id']}.json"
            if path.exists():
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    out = continuation(model, tok, row, arm)
                    save(path, {**out, "site": site})


def samples(partial, pulse=False):
    for row in read(DESIGN)["panel"]:
        for arm in ("W8", *PULSE_ARMS) if pulse else ARMS:
            path = (
                RUN
                / (PULSE if arm in PULSE_ARMS else SPLIT)
                / arm
                / f"{row['id']}.json"
            )
            if partial and not path.exists():
                continue
            r = read(path)
            assert (r["id"], r["arm"], r["site"], r["depth"]) == (
                row["id"],
                arm,
                row["site"],
                24,
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                r["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            if arm != "W8":
                cut, width = window(row, arm)
                assert r["cut"] == r["verified_prefix_tokens"] == cut
                assert r["verified_prefix_sha256"] == digest(row["prefix"][:cut])
                if width is not None:
                    assert r["native_budget"] == width and r["native_steps"] == min(
                        width, r["steps"] - cut
                    )
            yield row, r, answer_key(f"qwen-retention-train-{row['id']}", r["text"])


def summarize(results):
    from writer_followup_score import math_pair

    panel = read(DESIGN)["panel"]
    groups = {}
    for g in ("recover", "preserve"):
        ids = [r["id"] for r in panel if r["group"] == g]
        groups[g] = {
            "n": len(ids),
            "correct": {a: sum(results[a][i]["correct"] for i in ids) for a in ARMS},
            "truncated": {a: sum(not results[a][i]["eos"] for i in ids) for a in ARMS},
            "paired": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("carry-before", "carry-after"),
                    ("rebuild-before", "rebuild-after"),
                    ("rebuild-before", "carry-before"),
                    ("rebuild-after", "carry-after"),
                )
            },
        }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "groups": groups,
            "rows": results,
            "exact_w8_replays": sum(
                read(RUN / SPLIT / "W8" / f"{r['id']}.json")["matches_archive"]
                for r in panel
            ),
        },
    )


def summarize_pulse(results):
    import numpy as np

    from writer_followup_score import math_pair

    assert (
        read(RUN / (PULSE + "-design.json"))["handoff_panel_sha256"]
        == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    )
    panel = read(DESIGN)["panel"]
    groups = {}
    for g in ("recover", "preserve"):
        ids = [r["id"] for r in panel if r["group"] == g]
        vals = {
            a: np.array([results[a][i]["correct"] for i in ids], dtype=float)
            for a in ("W8", *PULSE_ARMS)
        }
        diff = vals["pulse-line"] - (vals["pulse-leading"] + vals["pulse-trailing"]) / 2
        draws = np.random.default_rng(27112802).choice(diff, (30000, len(ids))).mean(1)
        groups[g] = {
            "n": len(ids),
            "correct": {a: int(v.sum()) for a, v in vals.items()},
            "line_minus_mean_flanks": float(diff.mean()),
            "paired_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "pairs": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in (
                    ("pulse-line", "pulse-leading"),
                    ("pulse-line", "pulse-trailing"),
                    ("pulse-leading", "pulse-trailing"),
                )
            },
        }
    save(RUN / (PULSE + "-scores.json"), {"groups": groups, "rows": results})


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    arg.add_argument("--pulse", action="store_true")
    args = arg.parse_args()
    if args.action == "prepare":
        prepare_pulse() if args.pulse else prepare()
    else:
        worker(args.action, pulse=args.pulse)
