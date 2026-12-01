"""Continue W8 at full depth with matched observational and intervention-verified token labels."""

import argparse

from writer_action_study import DESIGN, LEARNED, OLD, PLAN, ROOT
from writer_followup import read
from writer_fork_train import train_sequence
from writer_task_policy import sha
from writer_task_train import text_eval


def train(arm):
    cfg, plan = read(DESIGN), read(PLAN)
    assert plan["design_sha256"] == sha(DESIGN) and cfg["warm_train_sha256"] == sha(
        OLD / "train.json"
    )
    selected = set(plan["selected"][arm])
    archive = read(OLD / "train.json")
    order = [entry for epoch in plan["epochs"] for entry in epoch]

    def sample(entry):
        kind, i = entry
        if kind == "fork":
            row = plan["rows"][i]
            # Both arms compute this extra head position on every fork. The mask
            # only determines whether its CE is included in the objective.
            return (
                row["prefix"] + [row["target"]],
                0,
                len(row["prefix"]) - 1,
                row["id"] in selected,
            )
        row = archive[i]
        return row["ids"], row["positions"][0], None, False

    train_sequence(
        arm,
        ROOT,
        DESIGN,
        PLAN,
        cfg["warm_sha256"],
        order,
        sample,
        cfg["lr"],
        cfg["ce_weight"],
        32,
        cfg["epochs"] * 3 * len(plan["rows"]),
        cfg["epochs"] * len(selected),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=LEARNED)
    p.add_argument("--text", action="store_true")
    a = p.parse_args()
    if a.text:
        text_eval(a.arm, ROOT)
    else:
        train(a.arm)
