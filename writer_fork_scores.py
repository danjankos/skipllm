"""Paired numeric scoring and source validation for the fork-position experiment."""

import hashlib

from answer_recovery import answer_key
from writer_followup import read
from writer_fork_study import ARMS, DESIGN, LEARNED, OLD, PLAN, ROOT, W8
from writer_task_policy import sha
from writer_task_scores import summarize as summarize_policy


def samples(panel, partial):
    design = read(DESIGN)
    digests = {"uniform": design["warm_sha256"], "W0": None, "W8": None}
    for arm in LEARNED:
        path = ROOT / (arm + "-train.json")
        if path.exists():
            trace = read(path)
            assert trace["plan_sha256"] == sha(PLAN) and trace["design_sha256"] == sha(
                DESIGN
            )
            assert trace["warm_sha256"] == design["warm_sha256"]
            digests[arm] = trace["checkpoint_sha256"]
    for q in design["panels"][panel]:
        for arm in ARMS:
            folder = (
                OLD / "fresh"
                if panel == "prior" and arm not in LEARNED
                else ROOT / panel
            )
            f = folder / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            row = read(f)
            assert (row["arm"], row["id"], row["depth"], row["site"]) == (
                arm,
                q["id"],
                24,
                q["site"],
            )
            assert tuple(row["sources"]) == (() if arm == "W0" else W8)
            assert row.get("checkpoint_sha256") == digests[arm]
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in row["gpu"]
            assert 0 < row["steps"] <= 2048 and (row["eos"] or row["steps"] == 2048)
            if panel == "new":
                tokens = row["span_token_ids"]
                assert len(tokens) == row["steps"] - int(row["eos"])
                assert (
                    hashlib.sha256(str(tokens).encode()).hexdigest()
                    == row["generated_ids_sha256"]
                )
            yield q, row, answer_key(f"qwen-retention-train-{q['id']}", row["text"])


def summarize(panel, results):
    primary = (("at-fork", "anywhere"), ("at-fork", "near-matched"))
    contrasts = [
        *primary,
        *((a, "uniform") for a in LEARNED),
        *((a, "W8") for a in ("W0", "uniform", *LEARNED)),
        *((a, "W0") for a in ("uniform", *LEARNED)),
    ]
    summarize_policy(
        panel,
        results,
        design=DESIGN,
        root=ROOT,
        arms=ARMS,
        primary=primary,
        contrasts=contrasts,
    )
