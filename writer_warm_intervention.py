"""Verify the effect of one native token on real errors of the deployed warm Writer."""

import argparse
import fcntl
from collections import Counter
from fractions import Fraction

from answer_recovery import answer_key
from writer_followup import read, save
from writer_fork_study import ROOT
from writer_placement import load
from writer_task_fork import intervene
from writer_task_policy import install, sha

PLAN = ROOT / "warm-training-errors.json"
FOLDER = ROOT / "warm-native-token"


def worker(site):
    model, tok = load()
    plan = read(PLAN)
    digest = install(model, "uniform")
    assert digest == plan["warm_checkpoint_sha256"]
    FOLDER.mkdir(exist_ok=True)
    for q in plan["cases"]:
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
                item = {
                    **q,
                    "w8_next": q["warm_next"],
                    "native_tokens": []
                    if q["native_next"] is None
                    else [q["native_next"]],
                    "native_ended": q["native_next"] is None,
                }
                r = intervene(model, tok, item, "native-one")
                assert r["changed_greedy_steps"] == 1 and r["forced_steps"] == 1
                save(f, {**r, "checkpoint_sha256": digest})


def samples(partial):
    plan = read(PLAN)
    for q in plan["cases"]:
        f = FOLDER / f"{q['id']}.json"
        if partial and not f.exists():
            continue
        r = read(f)
        assert (
            r["id"],
            r["site"],
            r["depth"],
            r["checkpoint_sha256"],
            r["checked_common_prefix"],
        ) == (q["id"], q["site"], 24, plan["warm_checkpoint_sha256"], q["at"])
        assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]] in r[
            "gpu"
        ]
        assert r["changed_greedy_steps"] == r["forced_steps"] == 1 and (
            r["eos"] or r["steps"] == 2048
        )
        yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def report():
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings
    from writer_task_policy import ROOT as old

    blind = blind_readings()
    orig = read(old / "training-divergence.json")["rows"]
    rows = {}
    counts = Counter()
    pairs = []
    for q, r, key in samples(False):
        a = blind.get(key) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + key)
        correct = a["answer"] is not None and Fraction(a["answer"]) == Fraction(
            orig[str(q["id"])]["gold"]
        )
        warm = q["group"] == "preserve"
        changed = warm != correct
        counts[(q["group"], changed)] += 1
        rows[q["id"]] = {
            "group": q["group"],
            "warm_correct": warm,
            "after_native_token": correct,
            "answer": a["answer"],
            "evidence": a["evidence"],
            "key": key,
            "changed": changed,
            "in_old_40": q["in_old_40"],
            "identical_old_fork": q["identical_old_fork"],
        }
        if changed:
            pair = (
                (q["warm_next"], q["native_next"])
                if warm
                else (q["native_next"], q["warm_next"])
            )
            pairs.append(
                {
                    "id": q["id"],
                    "input_ids": q["ids"] + q["shared"],
                    "winner_token": pair[0],
                    "loser_token": pair[1],
                    "group": q["group"],
                    "site": q["site"],
                }
            )
    save(
        ROOT / "warm-intervention-scores.json",
        {
            "plan_sha256": sha(PLAN),
            "n": len(rows),
            "groups": {
                g: {"n": counts[g, True] + counts[g, False], "changed": counts[g, True]}
                for g in ("recover", "preserve")
            },
            "verified_training_pairs": pairs,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("local", "diamond", "x570", "report"))
    a = p.parse_args().action
    if a == "report":
        report()
    else:
        worker(a)
