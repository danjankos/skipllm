"""Combine paired timing and final mathematical correctness, checking response fingerprints."""

import csv
import json
from pathlib import Path

import numpy as np

RUN = Path("results/three-cycles")


def main():
    with (RUN / "recovered-answers.csv").open() as f:
        scored = {
            (r["arm"], int(r["question_id"]), r["response_id"]): int(r["correct"])
            for r in csv.DictReader(f)
            if r["panel"] == "replication"
        }
    results = {}
    for filename in ("latency", "latency-test"):
        data = json.loads((RUN / f"{filename}.json").read_text())
        rows = data["records"]
        if len(rows) != 12 or len({r["id"] for r in rows}) != 12:
            raise ValueError("Expected 12 distinct timing questions")
        rng = np.random.default_rng(73891)
        draws = rng.integers(0, len(rows), size=(20000, len(rows)))
        native = np.array([r["modes"]["full35"]["total_seconds"] for r in rows])
        summary = {}
        for arm in rows[0]["modes"]:
            seconds = np.array([r["modes"][arm]["total_seconds"] for r in rows])
            speedups = native[draws].sum(1) / seconds[draws].sum(1)
            values = {
                "total_seconds": seconds.sum(),
                "aggregate_speedup": native.sum() / seconds.sum(),
                "paired_bootstrap_95": np.quantile(speedups, [0.025, 0.975]).tolist(),
                "median_decode_ms_per_step": data["summary"][arm]["median_ms_per_token"],
                "total_steps": data["summary"][arm]["total_steps"],
            }
            if filename == "latency-test":
                arm_name = "three15-tail" if arm == "fixed20" else arm
                keys = [(arm_name, int(r["id"]), r["modes"][arm]["response_id"]) for r in rows]
                values["identical_responses_to_accuracy_run"] = sum(k in scored for k in keys)
                if all(k in scored for k in keys):
                    values["correct"] = sum(scored[k] for k in keys)
                    values["correct_per_minute"] = values["correct"] * 60 / seconds.sum()
            summary[arm] = values
        results[filename] = {"device": data["gpu"], "prompts": len(rows), "modes": summary}
    (RUN / "performance.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
