"""Compare registered adaptive and fixed paths by paired final answers and executed depth."""

import json
from collections import Counter
from decimal import Decimal

from adaptive29_data import RUN
from check_trained_decode import WORKED_INSTRUCTION, worked_final_number
from experiment import write_json
from front_three_report import paired


def main():
    qids = json.loads((RUN / "question-ids.json").read_text())
    study = json.loads((RUN / "study.json").read_text())
    if len(qids) != study["n"] or len(set(qids)) != study["n"]:
        raise ValueError("Incorrect number of distinct evaluation questions")
    policies = {
        "full35": 35,
        "fixed29": 29,
        "static32": 32,
        "periodic2": None,
        "selector2": None,
        "periodic4": None,
        "selector4": None,
        "periodic6": None,
        "selector6": None,
        "tiered": None,
        "tiered-periodic": None,
        "replay29": 29,
        "new29": 29,
    }
    counts = {}
    answers = {}
    correct = {}
    gold = None
    for name, fixed in policies.items():
        d = json.loads((RUN / f"{name}.json").read_text())
        rows = d["records"]
        if not (
            d["instruction"] == WORKED_INSTRUCTION
            and d["max_new_tokens"] == 1024
            and [int(r["id"]) for r in rows] == qids
            and "4090" in d["execution"]["gpu"]
        ):
            raise ValueError(f"Panel mismatch on {name}")
        if name.startswith(("selector", "periodic")):
            policy = d["depth_policy"]
            if policy["type"] != name[:-1] or policy["deep_quota"] != int(name[-1]):
                raise ValueError(f"Incorrect schedule on {name}")
        elif name in ("tiered", "tiered-periodic", "static32") and d["depth_policy"]["type"] != name:
            raise ValueError(f"Incorrect depth policy on {name}")
        if gold is None:
            gold = {int(r["id"]): Decimal(r["gold"]) for r in rows}
        hist = Counter()
        steps = eos = up = down = 0
        answers[name] = {}
        correct[name] = {}
        for i, r in zip(qids, rows, strict=True):
            m = next(iter(r["modes"].values()))
            assert Decimal(r["gold"]) == gold[i]
            a = worked_final_number(m["text"]) if m["eos"] else None
            answers[name][i] = a
            correct[name][i] = a == gold[i]
            n = m["steps"]
            steps += n
            eos += m["eos"]
            if "depth_counts" in m:
                per = {int(k): v for k, v in m["depth_counts"].items()}
                if sum(per.values()) != n:
                    raise ValueError(f"Missing decode steps: {name} {i}")
                if name in ("tiered", "tiered-periodic"):
                    for depth, q in ((29, 2), (32, 4), (35, 2)):
                        if not 0 <= per[depth] - (n // 8) * q <= min(q, n % 8):
                            raise ValueError("Three-depth quota violation")
                elif fixed is None:
                    quota = d["depth_policy"]["deep_quota"]
                    if not (0 <= per[35] - (n // 8) * quota <= min(quota, n % 8)):
                        raise ValueError("Depth quota violation")
                else:
                    assert per[fixed] == n
                hist.update(per)
                up += m["depth_increases"]
                down += m["depth_decreases"]
            else:
                hist[fixed] += n
        executed = sum(k * v for k, v in hist.items())
        counts[name] = {
            "correct": sum(correct[name].values()),
            "questions": len(qids),
            "decode_tokens": steps,
            "depth_counts": dict(hist),
            "mean_layers_per_token": executed / steps,
            "mean_layer_executions_per_question": executed / len(rows),
            "mean_generated_tokens": steps / len(rows),
            "eos": eos,
            "parseable": sum(v is not None for v in answers[name].values()),
            "final_number_matches_full": sum(
                v is not None and v == answers["full35"][i] for i, v in answers[name].items()
            ),
            "depth_increases": up,
            "depth_decreases": down,
        }
    comparisons = [
        ("fixed29", "selector2"),
        ("periodic2", "selector2"),
        ("fixed29", "selector4"),
        ("static32", "selector4"),
        ("periodic4", "selector4"),
        ("full35", "selector4"),
        ("tiered-periodic", "tiered"),
        ("static32", "tiered"),
        ("selector4", "tiered"),
        ("fixed29", "selector6"),
        ("periodic6", "selector6"),
        ("selector4", "selector6"),
        ("full35", "selector6"),
        ("fixed29", "new29"),
        ("fixed29", "replay29"),
        ("replay29", "new29"),
    ]
    out = {
        "counts": counts,
        "paired": {f"{c}_vs_{r}": paired(correct[r], correct[c]) for r, c in comparisons},
        "final_answers": [
            {
                "id": i,
                "gold": str(gold[i]),
                "predictions": {k: str(a[i]) if a[i] is not None else None for k, a in answers.items()},
            }
            for i in qids
        ],
        "metric": "GSM8K numeric final #### answer with EOS; 96 fresh test rows; depths include all decode steps through EOS, prefill excluded",
    }
    write_json(RUN / "math-results.json", out)
    for k, v in counts.items():
        print(
            k, v["correct"], round(v["mean_layers_per_token"], 3), v["final_number_matches_full"], flush=True
        )


if __name__ == "__main__":
    main()
