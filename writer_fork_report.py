"""Audit completed fork runs and relate decision-token replay to free math outcomes."""

import re
from collections import Counter
from itertools import combinations
from statistics import mean, median

from transformers import AutoTokenizer

from writer_followup import read, save
from writer_followup_score import math_pair
from writer_fork_study import ARMS, DESIGN, LEARNED, OLD, PLAN, ROOT
from writer_fork_transfer import NEW, TRAIN
from writer_placement import MODEL
from writer_task_policy import sha


def run():
    spec = read(DESIGN)
    fit = read(PLAN)
    choices = list(fit["choices"].values())
    traces = [read(ROOT / (a + "-train.json")) for a in LEARNED]
    assert all(
        t["plan_sha256"] == sha(PLAN)
        and t["counts"] == traces[0]["counts"]
        and t["scope"] == traces[0]["scope"]
        and t["steps"] == 480
        for t in traces
    )
    audits = {a: read(ROOT / (a + "-text.json")) for a in LEARNED}
    assert all(
        x["audit"]["restored_own_logits_exact"] and x["audit"]["cost_equal_to_w8"]
        for x in audits.values()
    )
    pos = {
        a: {
            "mean_target_nll": mean(c["nll"][a] for c in choices),
            "mean_absolute_nll_gap_to_fork": mean(
                abs(c["nll"][a] - c["nll"]["at-fork"]) for c in choices
            ),
            "median_distance_to_fork": median(
                abs(c["positions"][a] - c["positions"]["at-fork"]) for c in choices
            ),
        }
        for a in LEARNED
    }
    new = read(ROOT / "new-scores.json")
    prior = read(ROOT / "prior-scores.json")
    previous = read(OLD / "fresh-scores.json")
    for a in ("W0", "W8", "uniform"):
        assert prior["rows"][a] == previous["rows"][a]
    mech = read(ROOT / "mechanism.json")
    cf = read(ROOT / "counterfactual-scores.json")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    panels = {}
    for panel, plan in (("training", TRAIN), ("transfer", NEW)):
        rows = read(plan)["panel"]
        branch = cf[panel]["rows"]
        replay = mech[panel]["rows"]
        examples = {}
        for q in rows:
            i = str(q["id"])
            reference = (q["native_tokens"][0], q["w8_next"])
            native, relocated = [tok.decode([v]) for v in reference]
            preferred, alternative = (r[i] for r in (branch["winner"], branch["loser"]))
            label = (
                ("supports" if preferred["correct"] else "reverses")
                if preferred["correct"] != alternative["correct"]
                else "both-correct"
                if preferred["correct"]
                else "both-wrong"
            )
            examples[i] = {
                "at": q["at"],
                "group": q["group"],
                "w0_token": native,
                "w8_token": relocated,
                "either_token_has_digit_or_arithmetic_sign": bool(
                    re.search(r"[0-9+*/=×÷−-]", native + relocated)
                ),
                "letter_word_pair": all(
                    bool(re.fullmatch(r"[A-Za-z]+", s.strip()))
                    for s in (native, relocated)
                ),
                "warm_branch_outcome": label,
            }
        by_arm = {}
        for a in ARMS:
            rec = replay[a]
            both = {i: bool(r["arrived"] and r["winner"]) for i, r in rec.items()}
            by_arm[a] = {}
            for group in ("all", "supports", "reverses", "both-correct", "both-wrong"):
                ids = [
                    i
                    for i in examples
                    if group == "all" or examples[i]["warm_branch_outcome"] == group
                ]
                by_arm[a][group] = {
                    "n": len(ids),
                    "correct": sum(rec[i]["correct"] for i in ids),
                    "forced_prefix_top1_winner": sum(rec[i]["winner"] for i in ids),
                    "spontaneous_arrival_and_winner": sum(both[i] for i in ids),
                    "spontaneous_winner_and_correct": sum(
                        both[i] and rec[i]["correct"] for i in ids
                    ),
                }
        arm_pairs = {
            a + " vs " + b: math_pair(replay[a], replay[b])
            for a, b in combinations(
                ("at-fork", "anywhere", "near-matched", "uniform"), 2
            )
        }
        panels[panel] = {
            "n": len(rows),
            "median_prefix_length": median(q["at"] for q in rows),
            "letter_word_pairs": sum(r["letter_word_pair"] for r in examples.values()),
            "digit_or_arithmetic_sign_pairs": sum(
                r["either_token_has_digit_or_arithmetic_sign"]
                for r in examples.values()
            ),
            "branch_outcome": dict(
                Counter(r["warm_branch_outcome"] for r in examples.values())
            ),
            "by_arm": by_arm,
            "pairs": arm_pairs,
            "records": examples,
        }
    freeze_ids = {q["id"] for q in read(NEW)["panel"]} | set(read(NEW)["terminal_ids"])
    native_w8 = {
        int(i)
        for i, r in new["rows"]["W0"].items()
        if r["correct"] != new["rows"]["W8"][i]["correct"]
    }
    assert freeze_ids == native_w8
    qsets = [{str(q["id"]) for q in spec["panels"][p]} for p in ("new", "prior")]
    assert not qsets[0] & qsets[1]
    for a in ARMS:
        assert set(new["rows"][a]) == qsets[0] and set(prior["rows"][a]) == qsets[1]
    # Compare the changed Writer to the checkpoint it actually starts from. This
    # localizes gains and losses that cancel in the aggregate mathematical score.
    warm_strata = {}
    for name, result in (("new", new), ("prior", prior)):
        by_state = {}
        for native in (False, True):
            for warm in (False, True):
                ids = [
                    i
                    for i, r in result["rows"]["W0"].items()
                    if r["correct"] == native
                    and result["rows"]["uniform"][i]["correct"] == warm
                ]
                by_state[f"W0={native},uniform={warm}"] = {
                    "n": len(ids),
                    "correct": {
                        a: sum(result["rows"][a][i]["correct"] for i in ids)
                        for a in ARMS
                    },
                }
        warm_strata[name] = by_state
    save(
        ROOT / "report.json",
        {
            "panels": panels,
            "strata_native_vs_warm": warm_strata,
            "training_positions": pos,
            "train_counts": traces[0]["counts"],
            "trained_params": sum(traces[0]["scope"].values()),
            "training_seconds": {r["arm"]: r["gpu_seconds"] for r in traces},
            "design_sha256": sha(DESIGN),
            "plan_sha256": sha(PLAN),
            "text_top1": {a: r["summary"]["top1"] for a, r in audits.items()},
            "warm_text_top1": read(OLD / "uniform-text.json")["summary"]["top1"],
            "new_scores_sha256": sha(ROOT / "new-scores.json"),
            "prior_scores_sha256": sha(ROOT / "prior-scores.json"),
            "counterfactual_scores_sha256": sha(ROOT / "counterfactual-scores.json"),
            "new_terminal_forks": read(NEW)["terminal_ids"],
        },
    )


if __name__ == "__main__":
    run()
