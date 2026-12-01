"""Compare deployable native-Writer windows with W8 on new GSM8K development questions."""

import argparse
import fcntl
import hashlib
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from answer_recovery import answer_key
from writer_followup import generate, greedy_decode, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import MODEL, chat_ids, data, load
from writer_trial import conditional

SPLIT = "online-pulse"
DESIGN = RUN / (SPLIT + "-design.json")
ARMS = ("W0", "W8", "on-equals", "on-position")


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from depth_study import read_rows
    from writer_followup import RUN as ORACLE
    from writer_reasoning_handoff import DESIGN as HANDOFF
    from writer_retention_dev import normalized
    from writer_rollout_digits import archived_w8

    seed = 27112804
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    calibration = read(HANDOFF)["panel"]
    widths, starts = [], []
    for x in calibration:
        raw = archived_w8(x["source_split"], x["id"])
        encoded = tok.encode(raw["text"], add_special_tokens=False)
        assert (
            hashlib.sha256(str(encoded).encode()).hexdigest()
            == raw["generated_ids_sha256"]
        )
        first = next(
            (j + 1 for j, t in enumerate(encoded) if "=" in tok.decode([t])), None
        )
        if first is not None:
            starts.append(first)
        widths.append(x["after"] - x["before"])
    width, start = round(median(widths)), round(median(starts))
    records = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    coverage = read(RUN / "coverage-design.json")
    train_ids = set(coverage["replaced_math"]) | {
        r["id"] for r in data()["train"] if r["source"] == "gsm8k-train"
    }
    seen = {normalized(records[i]["question"]) for i in train_ids}
    for previous in (
        read(RUN / "retention-design.json")["retention-dev"],
        coverage["coverage-dev"],
        read(ORACLE / "design.json")["panels"]["val"],
    ):
        seen.update(normalized(q["question"]) for q in previous)
    test = next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    seen.update(
        map(normalized, pq.read_table(test, columns=["question"]).column(0).to_pylist())
    )
    candidates = list(range(len(records)))
    random.Random(seed).shuffle(candidates)
    panel, gold = [], {}
    for i in candidates:
        row = records[i]
        question = row["question"].strip()
        key = normalized(question)
        if key in seen:
            continue
        seen.add(key)
        slot = len(panel) * 13 % 32
        panel.append(
            {
                "id": i,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if slot < 20 else "diamond" if slot < 31 else "x570",
            }
        )
        gold[str(i)] = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if len(panel) == 256:
            break
    assert len(panel) == 256
    design = {
        "panel": panel,
        "seed": seed,
        "arms": ARMS,
        "width": width,
        "position": start,
        "calibration_questions": len(calibration),
        "calibration_equals_found": len(starts),
        "primary": "Paired final-answer accuracy of on-equals versus W8. Secondary paired comparisons to the fixed-position window and full native W0. Random 256 distinct GSM8K train development questions excluded from Qwen study training and prior development. No generated outcomes used in sampling.",
        "protocol": "Each 24-layer model gets the same prompt, GPU family, greedy decoding and total cap of 2048 tokens. At the first ASCII equals sign in generated output, process that token and the following steps with W0 for a fixed budget, then switch back to W8 with the actual cache. If no trigger, remain W8. Fixed-position control uses the median first-equals position, budget is the median calculation-line token count, both frozen from 126 past W8 trajectories. Never force or replay any token during this experiment.",
    }
    if DESIGN.exists() and read(DESIGN)["panel"] != panel:
        raise ValueError("Preselected online pulse sample changed")
    save(DESIGN, design)
    save(RUN / (SPLIT + "-gold.json"), gold)


def online(model, tok, row, arm, spec, equals_tokens):
    index = 0
    start = None
    with ExitStack() as stack:
        stack.enter_context(route(model, W8, 24))

        def step(ids, cache):
            nonlocal index, start
            if cache is not None and start is None:
                trigger = (
                    int(ids.item()) in equals_tokens
                    if arm == "on-equals"
                    else index == spec["position"]
                )
                if trigger:
                    start = index
                    stack.close()
            if start is not None and index == start + spec["width"]:
                stack.enter_context(route(model, W8, 24))
            index += 1
            return conditional(model, ids, cache)

        out = greedy_decode(model, tok, row, step, max_new_tokens=2048)
    return {
        **out,
        "arm": arm,
        "depth": 24,
        "trigger": start,
        "native_steps": 0
        if start is None
        else min(out["steps"] - start, spec["width"]),
    }


def worker(site):
    model, tok = load()
    spec = read(DESIGN)
    # The tokenizer uses byte-level BPE. '=' is an ASCII byte with the same vocabulary spelling.
    equals_tokens = {v for k, v in tok.get_vocab().items() if "=" in k}
    assert equals_tokens and all("=" in tok.decode([t]) for t in equals_tokens)
    for row in spec["panel"]:
        if row["site"] != site:
            continue
        for arm in ARMS:
            path = RUN / SPLIT / arm / f"{row['id']}.json"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    out = (
                        generate(model, tok, row, arm, max_new_tokens=2048)
                        if arm in ("W0", "W8")
                        else online(model, tok, row, arm, spec, equals_tokens)
                    )
                    save(path, {**out, "site": site})


def samples(partial):
    spec = read(DESIGN)
    for q in spec["panel"]:
        for arm in ARMS:
            path = RUN / SPLIT / arm / f"{q['id']}.json"
            if partial and not path.exists():
                continue
            r = read(path)
            assert (r["id"], r["arm"], r["site"], r["depth"]) == (
                q["id"],
                arm,
                q["site"],
                24,
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            if arm.startswith("on-"):
                start = r["trigger"]
                assert r["native_steps"] == (
                    0 if start is None else min(spec["width"], r["steps"] - start)
                )
                if arm == "on-position" and start is not None:
                    assert start == spec["position"]
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def summarize(results):
    from transformers import AutoTokenizer

    from writer_followup_score import math_pair

    spec = read(DESIGN)
    ids = [q["id"] for q in spec["panel"]]
    assert all(set(x) == set(ids) for x in results.values())
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def exact_ids(raw):
        tokens = tok.encode(raw["text"], add_special_tokens=False)
        return (
            tokens
            if hashlib.sha256(str(tokens).encode()).hexdigest()
            == raw["generated_ids_sha256"]
            else None
        )

    baseline = {i: read(RUN / SPLIT / "W8" / f"{i}.json") for i in ids}
    archived_tokens = {i: exact_ids(r) for i, r in baseline.items()}
    use = {}
    for arm in ("on-equals", "on-position"):
        raws = [read(RUN / SPLIT / arm / f"{i}.json") for i in ids]
        use[arm] = {
            "triggered": sum(r["trigger"] is not None for r in raws),
            "mean_native_steps": sum(r["native_steps"] for r in raws) / len(ids),
            "full_windows": sum(r["native_steps"] == spec["width"] for r in raws),
            "fraction_of_generation_steps_native": sum(r["native_steps"] for r in raws)
            / sum(r["steps"] for r in raws),
        }
        checked_starts = checked_tokens = 0
        for r in raws:
            i = r["id"]
            if r["trigger"] is None:
                assert r["generated_ids_sha256"] == baseline[i]["generated_ids_sha256"]
            original = archived_tokens[i]
            if original is None:
                continue
            start = (
                spec["position"]
                if arm == "on-position"
                else next(
                    (j + 1 for j, t in enumerate(original) if "=" in tok.decode([t])),
                    None,
                )
            )
            expected = (
                start if start is not None and start < baseline[i]["steps"] else None
            )
            assert r["trigger"] == expected
            checked_starts += 1
            actual = exact_ids(r)
            if actual is not None and start is not None:
                assert actual[:start] == original[:start]
                checked_tokens += 1
        use[arm].update(trigger_checks=checked_starts, prefix_id_checks=checked_tokens)
    pairs = {
        a + " vs " + b: math_pair(results[a], results[b], ids)
        for a, b in (
            ("on-equals", "W8"),
            ("on-position", "W8"),
            ("on-equals", "on-position"),
            ("W8", "W0"),
            ("on-equals", "W0"),
        )
    }
    save(
        RUN / (SPLIT + "-scores.json"),
        {
            "correct": {
                a: sum(x["correct"] for x in v.values()) for a, v in results.items()
            },
            "truncated": {
                a: sum(not x["eos"] for x in v.values()) for a, v in results.items()
            },
            "use": use,
            "pairs": pairs,
            "old_answer_strata": {
                f"W0={native},W8={w8}": {
                    "n": len(group),
                    "on_equals_correct": sum(
                        results["on-equals"][i]["correct"] for i in group
                    ),
                    "on_position_correct": sum(
                        results["on-position"][i]["correct"] for i in group
                    ),
                }
                for native in (False, True)
                for w8 in (False, True)
                if (
                    group := [
                        i
                        for i in ids
                        if results["W0"][i]["correct"] == native
                        and results["W8"][i]["correct"] == w8
                    ]
                )
            },
            "rows": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        worker(action)
