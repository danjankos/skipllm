"""Analyze frozen W8 adaptation results at the original training length cutoff."""

from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from depth_study import read_rows
from writer_followup import read, save
from writer_followup_score import math_pair
from writer_kv23 import RUN
from writer_placement import MODEL, data


def run():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    records = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    panel = read(RUN / "retention-design.json")["retention-dev"]
    train = {r["id"]: r for r in data()["train"] if r["source"] == "gsm8k-train"}
    assert len(train) == 384 and max(len(r["ids"]) for r in train.values()) <= 192
    lengths = {
        r["id"]: len(r["ids"])
        + len(tok.encode(records[r["id"]]["answer"], add_special_tokens=False))
        for r in panel
    }
    assert set(train).isdisjoint(lengths)
    strata = {}
    for split in ("retention-dev", "retention-long"):
        path = RUN / (split + "-scores.json")
        if not path.exists():
            continue
        rows = {
            a: {int(i): r for i, r in arm.items()}
            for a, arm in read(path)["rows"].items()
        }
        table = {}
        draws = {}
        rng = np.random.default_rng(27112743)
        for label, small in (
            ("within_training_cutoff", True),
            ("beyond_training_cutoff", False),
        ):
            ids = [i for i, n in lengths.items() if (n <= 192) == small]
            if not ids:
                continue
            differences = np.array(
                [
                    int(rows["target23"][i]["correct"]) - int(rows["W8"][i]["correct"])
                    for i in ids
                ]
            )
            draws[label] = rng.choice(
                differences, (20000, len(ids)), replace=True
            ).mean(1)
            table[label] = {
                "n": len(ids),
                "native_correct": sum(rows["W0"][i]["correct"] for i in ids),
                "joint_vs_W8": math_pair(rows["target23"], rows["W8"], ids),
                "truncations": {
                    a: sum(not v[i]["eos"] for i in ids) for a, v in rows.items()
                },
            }
        if len(draws) == 2:
            contrast = draws["within_training_cutoff"] - draws["beyond_training_cutoff"]
            table["short_minus_long"] = {
                "estimate": table["within_training_cutoff"]["joint_vs_W8"]["delta"]
                - table["beyond_training_cutoff"]["joint_vs_W8"]["delta"],
                "stratified_bootstrap95": np.quantile(
                    contrast, [0.025, 0.975]
                ).tolist(),
            }
        strata[split] = table
    save(
        RUN / "training-length-coverage.json",
        {
            "threshold": 192,
            "length": "tokenized deployed question prompt plus untruncated human reference solution exactly as in original train selection",
            "strata": strata,
            "lengths": lengths,
        },
    )


if __name__ == "__main__":
    run()
