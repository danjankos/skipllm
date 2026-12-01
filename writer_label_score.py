"""Paired retention and final numeric accuracy across independent intervention-label batches."""

import re
from fractions import Fraction
from pathlib import Path

import numpy as np

from answer_recovery import answer_key
from writer_followup import read, save
from writer_followup_score import extract, math_pair
from writer_kv23 import W8
from writer_kv23_score import blind_readings
from writer_label_acquire import ACQ, SCORES
from writer_label_replication import (
    BASES,
    DESIGN,
    LABELS,
    ORD,
    ORIGINAL_PLAN,
    ROOT,
    SCOPES,
    SEED_ROOT,
    weights,
)
from writer_protection_score import verified_packets
from writer_task_policy import sha


def final_clock(question, text):
    """Read an explicit 24-hour clock answer in the HHMM format requested by the question."""
    if not text.strip() or not re.search(
        r"\b24[- ](?:hr|hour)s?\s+(?:time|format)\b", question, re.IGNORECASE
    ):
        return None
    match = re.fullmatch(
        r"(?:####\s*)?([01]?\d|2[0-3]):([0-5]\d)(?:\s*(?:hours|hrs))?[. ]*",
        text.strip().splitlines()[-1].strip(" *`"),
        re.IGNORECASE,
    )
    return str(100 * int(match[1]) + int(match[2])) if match else None


def samples(partial=False):
    cfg = read(DESIGN)
    fp = sha(DESIGN)
    digests = {"W0": None, "verified": cfg["warm_sha256"]}
    for a in LABELS:
        folder, arm = weights(a)
        train_file = folder / (arm + "-train.json")
        if train_file.exists():
            digests[a] = read(train_file)["checkpoint_sha256"]
    for q in cfg["panels"]["eval"]:
        for a in (*BASES, *LABELS):
            f = ROOT / "raw/eval" / a / (str(q["id"]) + ".json")
            if not f.exists() and partial:
                continue
            r = read(f)
            assert (
                r["id"],
                r["arm"],
                r["site"],
                r["panel"],
                r["depth"],
                tuple(r["sources"]),
            ) == (q["id"], a, q["site"], "eval", 24, () if a == "W0" else W8)
            assert r["design_sha256"] == fp and r["checkpoint_sha256"] == digests[a]
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield q, r, answer_key("qwen-retention-train-" + str(q["id"]), r["text"])


def estimate(delta, *, adjust=False):
    bounds = [0.0125, 0.9875] if adjust else [0.025, 0.975]
    rng = np.random.default_rng(27112923)
    draws = np.concatenate(
        [rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(80)]
    )
    return {
        "n": len(delta),
        "delta": float(np.mean(delta)),
        "interval": np.quantile(draws, bounds).tolist(),
        "quantiles": bounds,
    }


def summary(rows):
    ids = list(rows["verified"])
    warm = np.array([rows["verified"][i]["correct"] for i in ids], dtype=bool)
    native = np.array([rows["W0"][i]["correct"] for i in ids], dtype=bool)
    counts = {a: sum(v["correct"] for v in d.values()) for a, d in rows.items()}
    by_batch = {}
    effects = {}
    for batch in ("old", "new"):
        models = {
            scope: np.array(
                [
                    [rows[f"{batch}-{scope}-{s}"][i]["correct"] for i in ids]
                    for s in ORD
                ],
                dtype=bool,
            )
            for scope in SCOPES
        }
        pro, ctrl = models["protected"], models["matched"]
        stable_p = pro[:, warm].all(0)
        stable_c = ctrl[:, warm].all(0)
        avg = pro.mean(0) - ctrl.mean(0)
        stable = stable_p.astype(int) - stable_c.astype(int)
        effects[batch] = {"stable_retention": stable, "overall": avg}
        paired = {}
        for s in ORD:
            for a, b in (
                ("protected", "matched"),
                ("protected", "repair"),
                ("matched", "repair"),
                *((a, "verified") for a in SCOPES),
            ):
                left = f"{batch}-{a}-{s}"
                right = "verified" if b == "verified" else f"{batch}-{b}-{s}"
                paired[f"{s} {a} vs {b}"] = math_pair(rows[left], rows[right], ids)
        by_batch[batch] = {
            "overall": estimate(avg, adjust=batch == "new"),
            "stable_retention": {
                **estimate(stable, adjust=batch == "new"),
                "protected": int(stable_p.sum()),
                "matched": int(stable_c.sum()),
                "gains": int((stable == 1).sum()),
                "losses": int((stable == -1).sum()),
            },
            "orders": {a: models[a].sum(1).tolist() for a in SCOPES},
            "average_vs_warm": {
                a: estimate(x.mean(axis=0) - warm) for a, x in models.items()
            },
            "stably_correct_by_scope": {
                a: {
                    "initially_right": int(x[:, warm].all(0).sum()),
                    "initially_wrong": int(x[:, ~warm].all(0).sum()),
                }
                for a, x in models.items()
            },
            "stable_by_starting_models": {
                name: {
                    "questions": int(mask.sum()),
                    **{a: int(x[:, mask].all(axis=0).sum()) for a, x in models.items()},
                }
                for name, mask in (
                    ("both_correct", warm & native),
                    ("warm_only", warm & ~native),
                    ("native_only", ~warm & native),
                    ("both_wrong", ~warm & ~native),
                )
            },
            "pairs": paired,
        }
    return {
        "correct": counts,
        "starting_correct": int(warm.sum()),
        "by_batch": by_batch,
        "difference_between_label_batches": {
            k: estimate(effects["new"][k] - effects["old"][k]) for k in effects["new"]
        },
        "numeric_agreement_native": {
            a: sum(
                v["answer"] is not None
                and rows["W0"][i]["answer"] is not None
                and Fraction(v["answer"]) == Fraction(rows["W0"][i]["answer"])
                for i, v in d.items()
            )
            for a, d in rows.items()
        },
        "unresolved": {
            a: sum(v["answer"] is None for v in d.values()) for a, d in rows.items()
        },
        "truncated": {
            a: sum(not v["eos"] for v in d.values()) for a, d in rows.items()
        },
    }


def score():
    cfg = read(DESIGN)
    qs = cfg["panels"]["eval"]
    if any(
        not (ROOT / "raw/eval" / a / (str(q["id"]) + ".json")).exists()
        for q in qs
        for a in (*BASES, *LABELS)
    ):
        return False
    gold = read(ROOT / "eval-gold.json")
    blind = blind_readings()
    rows = {a: {} for a in (*BASES, *LABELS)}
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        i = str(q["id"])
        value = final_clock(q["question"], r["text"]) or v["answer"]
        rows[r["arm"]][i] = {
            "key": k,
            "answer": value,
            "evidence": v["evidence"],
            "eos": r["eos"],
            "correct": value is not None and Fraction(value) == Fraction(gold[i]),
        }
    assert all(set(d) == set(gold) for d in rows.values())
    save(
        ROOT / "eval-scores.json",
        {"design_sha256": sha(DESIGN), **summary(rows), "rows": rows},
    )
    return True


def intervention_outcomes(rows):
    # Restrict the reference group to the same questions on which the token could be changed.
    by_kind = {}
    for kind in ("arithmetic", "word"):
        arm = rows[kind]
        comparison = math_pair(arm, rows["verified"], arm)
        by_kind[kind] = {
            "interventions": comparison["n"],
            "initially_correct": comparison["right_correct"],
            "initially_wrong": comparison["n"] - comparison["right_correct"],
            "rescued": comparison["wins"],
            "harmed": comparison["losses"],
        }
    return by_kind


def audit_clock_answers(acquisition, questions, plan):
    from copy import deepcopy

    rows = deepcopy(acquisition["rows"])
    train_ids = {r["id"] for r in plan["rows"]}
    gold = read(ROOT / "acquire-gold.json")
    changes = []
    for arm, entries in rows.items():
        for i, v in entries.items():
            q = questions[int(i)]
            if "24" not in q["question"]:
                continue
            text = read(ACQ / arm / (i + ".json"))["text"]
            value = final_clock(q["question"], text)
            if value is None or (
                v["answer"] is not None and Fraction(value) == Fraction(v["answer"])
            ):
                continue
            changes.append(
                {
                    "arm": arm,
                    "id": q["id"],
                    "original": v["answer"],
                    "hhmm": value,
                    "evidence": text.strip().splitlines()[-1],
                }
            )
            v.update(answer=value, correct=Fraction(value) == Fraction(gold[i]))
    assert not train_ids.intersection(x["id"] for x in changes)
    return {
        "changes": changes,
        "reselected_labels": False,
        "affected_selected_questions": 0,
        "baseline_correct": {
            a: sum(v["correct"] for v in rows[a].values()) for a in BASES
        },
        "interventions": intervention_outcomes(rows),
    }


def audit():
    from depth_study import read_rows

    cfg = read(DESIGN)
    ac = read(SCORES)
    sel = read(ROOT / "selection.json")
    ev = read(ROOT / "eval-scores.json")
    assert (
        ac["design_sha256"]
        == ev["design_sha256"]
        == sel["design_sha256"]
        == sha(DESIGN)
    )
    assert cfg["prior_reports"] == [
        sha(SEED_ROOT / "report.json"),
        sha(SEED_ROOT / "repair-control/report.json"),
    ]
    assert sel["source_scores"] == sha(SCORES)
    archive = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    seen = set()
    for p, qs in cfg["panels"].items():
        gold = read(ROOT / (p + "-gold.json"))
        for q in qs:
            i = q["id"]
            src = archive[i]
            assert i not in seen and q["question"] == src["question"].strip()
            assert Fraction(gold[str(i)]) == Fraction(
                src["answer"].split("####")[-1].strip().replace(",", "")
            )
            seen.add(i)
    old_checkpoints = {}
    for a in LABELS:
        if a.startswith("old-"):
            folder, arm = weights(a)
            meta = read(folder / (arm + "-train.json"))
            assert meta["checkpoint_sha256"] == sha(folder / (arm + ".safetensors"))
            assert meta["warm_sha256"] == cfg["warm_sha256"]
            old_checkpoints[a] = meta["checkpoint_sha256"]
    oldrows = read(ORIGINAL_PLAN)["rows"]
    assert not ({r["id"] for r in oldrows} & seen)
    train = {}
    qac = {q["id"]: q for q in cfg["panels"]["acquire"]}
    for s in ORD:
        plan = read(ROOT / s / "plan.json")
        template = ORIGINAL_PLAN if s == "original" else SEED_ROOT / s / "plan.json"
        assert (
            sha(ROOT / s / "plan.json") == sel["plans"][s]
            and plan["epochs"] == read(template)["epochs"]
            and sha(template) == plan["source_order"]
        )
        assert (
            plan["rows"] == read(ROOT / "original/plan.json")["rows"]
            and len(plan["rows"]) == len(oldrows) == 55
        )
        for a in SCOPES:
            f = ROOT / s / (a + "-train.json")
            t = read(f)
            expected = plan["per_epoch"]["recover"] + (
                plan["per_epoch"].get("preserve", 0) if a != "repair" else 0
            )
            assert t["plan_sha256"] == sha(ROOT / s / "plan.json") and t[
                "design_sha256"
            ] == sha(DESIGN)
            assert (
                t["steps"] == 660
                and t["counts"]["math_ce_positions"] == 4 * expected
                and t["counts"]["kl_positions"] == 21120
                and sum(t["scope"].values()) == 19005440
            )
            assert (
                t["initial_logits_exact"]
                and t["installed_final_logits_exact"]
                and t["checkpoint_sha256"] == sha(ROOT / s / (a + ".safetensors"))
                and t["warm_sha256"] == cfg["weights"]
            )
            train[s + "-" + a] = {
                k: t[k] for k in ("checkpoint_sha256", "counts", "gpu_seconds")
            }
    assert len({v["counts"]["input_tokens"] for v in train.values()}) == 1
    lookup = {(x["id"], x["kind"]): x for x in plan["rows"]}
    assert len(lookup) == 55
    for x in plan["rows"]:
        i = str(x["id"])
        k = x["kind"]
        q = qac[x["id"]]
        base = read(ACQ / "verified" / (i + ".json"))
        pt = read(ACQ / "selection" / (i + ".json"))["items"][k]
        assert (
            base["generated_ids_sha256"] == x["student_sha256"] and pt["at"] == x["at"]
        )
        assert x["target"] == pt["teacher" if x["group"] == "recover" else "warm"]
        assert x["ids"] == q["ids"] + base["span_token_ids"][: x["at"]] + [x["target"]]
        before = ac["rows"]["verified"][i]["correct"]
        after = ac["rows"][k][i]["correct"]
        assert (before, after) == {
            "recover": (False, True),
            "preserve": (True, False),
            "stable": (True, True),
            "context": (True, True),
        }[x["group"]]
        if x["group"] == "stable":
            j = str(x["paired_id"])
            assert lookup[x["paired_id"], k]["group"] == "preserve"
            assert (
                qac[x["paired_id"]]["site"] == q["site"]
                and ac["rows"]["W0"][i]["correct"] == ac["rows"]["W0"][j]["correct"]
            )
    stable = [x["id"] for x in plan["rows"] if x["group"] == "stable"]
    assert len(stable) == len(set(stable)) and not set(stable) & {
        x["id"] for x in ac["labels"]
    }
    for p, d in (("acquire", ac), ("eval", ev)):
        gold = read(ROOT / (p + "-gold.json"))
        for data in d["rows"].values():
            assert all(
                r["correct"]
                == (
                    r["answer"] is not None
                    and Fraction(r["answer"]) == Fraction(gold[i])
                )
                for i, r in data.items()
            )
    assert sum(1 for _ in (ROOT / "raw/eval").glob("*/*.json")) == 20 * 512
    assert ac["raw_generations"] == sum(
        len(list((ACQ / k).glob("*.json"))) for k in (*BASES, "arithmetic", "word")
    )
    assert read(ORIGINAL_PLAN.parents[3] / "component-gate.json")["open_test"] is False
    packets, keys = verified_packets("ilab*-input.jsonl")
    rows = ev["rows"]
    warm_only = [
        i
        for i, v in rows["verified"].items()
        if v["correct"] and not rows["W0"][i]["correct"]
    ]
    cases = {
        i: {
            batch: sum(
                rows[a][i]["correct"] for a in LABELS if a.startswith(batch + "-")
            )
            for batch in ("old", "new")
        }
        for i in warm_only
    }
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "selection_sha256": sha(ROOT / "selection.json"),
            "acquire_sha256": sha(SCORES),
            "eval_sha256": sha(ROOT / "eval-scores.json"),
            "training": train,
            "old_checkpoints": old_checkpoints,
            "new_label_selection": sel,
            "warm_only_correct_runs_out_of_nine": cases,
            "acquisition_outcomes": intervention_outcomes(ac["rows"]),
            "acquisition_clock_audit": audit_clock_answers(ac, qac, plan),
            "accuracy": ev["correct"],
            "new_primary": {
                k: ev["by_batch"]["new"][k] for k in ("stable_retention", "overall")
            },
            "difference_between_label_batches": ev["difference_between_label_batches"],
            "acquisition_generations": ac["raw_generations"],
            "heldout_generations": 20 * 512,
            "blind_readings": len(keys),
            "blind_packets": packets,
            "official_gate_open": False,
        },
    )


if __name__ == "__main__":
    if not score():
        raise SystemExit("Waiting for evaluation trajectories or blind readings")
    audit()
