"""Find the first actual token on which native and W8 disagree, and whether distillation trained that position."""

import argparse
import fcntl
import hashlib
from fractions import Fraction

from answer_recovery import answer_key
from writer_followup import greedy_decode, read, save
from writer_kv23 import RUN
from writer_placement import load
from writer_ridge_data import DESIGN as CALIBRATION
from writer_ridge_data import ROLLOUT, TEACHER
from writer_task_policy import ROOT, sha
from writer_trial import conditional

FOLDER = ROOT / "train-native"
PLAN = ROOT / "native-completion-design.json"


def prepare():
    baseline = RUN / "ridge-calibration-answers.json"
    result = read(baseline)["rows"]
    rows = [q for q in read(CALIBRATION)["rollouts"] if result[str(q["id"])]["correct"]]
    assert len(rows) == 322
    save(
        PLAN,
        {
            "panel": rows,
            "w8_answers_sha256": sha(baseline),
            "purpose": "Post-training diagnostic on the 322 W8-correct original math training questions. Complete native trajectories with original hardware and greedy cap. Combine with the previously recorded 62 native trajectories and all 384 W8 trajectories. Measure numeric W8-only/native-only outcomes, exact first emitted-token difference and coverage by the fixed 48 training targets. All weights and evaluation panels frozen first.",
        },
    )


def worker(site):
    model, tok = load()
    FOLDER.mkdir(exist_ok=True)
    for q in read(PLAN)["panel"]:
        if q["site"] != site:
            continue
        f = FOLDER / f"{q['id']}.json"
        if f.exists():
            continue
        with f.with_suffix(".claim").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not f.exists():
                r = greedy_decode(
                    model,
                    tok,
                    q,
                    lambda ids, cache: conditional(model, ids, cache),
                    max_new_tokens=2048,
                    record_span=(0, 2048),
                )
                save(f, {**r, "arm": "W0", "site": site, "depth": 24})


def examples(partial=False):
    from pathlib import Path

    from depth_study import read_rows

    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    for q in read(PLAN)["panel"]:
        f = FOLDER / f"{q['id']}.json"
        if partial and not f.exists():
            continue
        r = read(f)
        assert (r["id"], r["site"], r["arm"], r["depth"]) == (
            q["id"],
            q["site"],
            "W0",
            24,
        )
        assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]] in r[
            "gpu"
        ]
        assert len(r["span_token_ids"]) == r["steps"] - int(r["eos"]) and (
            r["eos"] or r["steps"] == 2048
        )
        assert (
            hashlib.sha256(str(r["span_token_ids"]).encode()).hexdigest()
            == r["generated_ids_sha256"]
        )
        yield (
            {**q, "question": source[q["id"]]["question"]},
            r,
            answer_key(f"qwen-retention-train-{q['id']}", r["text"]),
        )


def score():
    from statistics import median

    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    chart = RUN / "ridge-calibration-answers.json"
    assert read(PLAN)["w8_answers_sha256"] == sha(chart)
    w8 = read(chart)["rows"]
    native = read(RUN / "ridge-teacher-miss-answers.json")["rows"]
    blind = blind_readings()
    for q, r, k in examples():
        a = blind.get(k) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + k)
        g = w8[str(q["id"])]["gold"]
        native[str(q["id"])] = {
            "correct": a["answer"] is not None and Fraction(a["answer"]) == Fraction(g),
            "answer": a["answer"],
            "gold": g,
            "key": k,
            "eos": r["eos"],
        }
    train = {r["id"]: r for r in read(ROOT / "train.json") if r["kind"] != "c4"}
    rows = {}
    for q in read(CALIBRATION)["rollouts"]:
        i = q["id"]
        base = w8[str(i)]
        ref = native[str(i)]
        raw = read(ROLLOUT / f"{i}.json")
        folder = FOLDER if base["correct"] else TEACHER
        alt = read(folder / f"{i}.json")
        x, y = (r["span_token_ids"] for r in (raw, alt))
        for tokens, r in ((x, raw), (y, alt)):
            assert (
                hashlib.sha256(str(tokens).encode()).hexdigest()
                == r["generated_ids_sha256"]
            )
        assert raw["site"] == alt["site"] == q["site"] and raw["gpu"] == alt["gpu"]
        shared = next(
            (j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
        )
        same = x == y and raw["eos"] == alt["eos"]
        if same:
            assert base["correct"] == ref["correct"]
        lesson = train[i]
        start = len(q["ids"])
        assert lesson["ids"][:start] == q["ids"]
        targets = lesson["ids"][start:]
        if lesson["kind"] != "human-reference":
            assert targets == (x if base["correct"] else y)
        common = not same and shared < len(targets) and targets[:shared] == x[:shared]
        in_budget = common and start + shared - 1 in lesson["positions"]
        rows[i] = {
            "w8_correct": base["correct"],
            "w0_correct": ref["correct"],
            "w8_answer": base["answer"],
            "w0_answer": ref["answer"],
            "gold": ref["gold"],
            "kind": lesson["kind"],
            "w8_sha256": raw["generated_ids_sha256"],
            "w0_sha256": alt["generated_ids_sha256"],
            "identical_emitted_sequence": same,
            "first_difference": None if same else shared,
            "w8_choice": x[shared] if shared < len(x) and not same else None,
            "native_choice": y[shared] if shared < len(y) and not same else None,
            "trained_trajectory_reaches_difference": common,
            "position_was_supervised": in_budget,
        }
    groups = {}
    for w0 in (False, True):
        for b in (False, True):
            take = [
                r
                for r in rows.values()
                if r["w8_correct"] == b and r["w0_correct"] == w0
            ]
            first = [
                r["first_difference"] for r in take if r["first_difference"] is not None
            ]
            groups[f"W0={w0},W8={b}"] = {
                "n": len(take),
                "identical_tokens": sum(r["identical_emitted_sequence"] for r in take),
                "reachable": sum(
                    r["trained_trajectory_reaches_difference"] for r in take
                ),
                "supervised_first": sum(r["position_was_supervised"] for r in take),
                "median_common_prefix_tokens_among_different": median(first)
                if first
                else None,
            }
    assert len(native) == len(rows) == 384
    save(
        ROOT / "training-divergence.json",
        {
            "groups": groups,
            "native_correct": sum(r["w0_correct"] for r in rows.values()),
            "w8_correct": sum(r["w8_correct"] for r in rows.values()),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570", "score"))
    a = p.parse_args().action
    if a == "prepare":
        prepare()
    elif a == "score":
        score()
    else:
        worker(a)
