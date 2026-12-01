"""Audit supervision, independent math outcomes, cache invariants, and the reliability of action labels."""

from collections import Counter
from itertools import combinations

from writer_action_later import FOLDER as LATER
from writer_action_study import (
    BASE,
    CASES,
    DESIGN,
    LEARNED,
    OLD,
    PILOT,
    PLAN,
    PREVIOUS_ROOT,
    ROOT,
)
from writer_followup import read, save
from writer_task_policy import sha


def answer_changes(result):
    changes = {}
    for comparator in ("uniform", "observed"):
        counts = Counter()
        for i, test in result["rows"]["verified"].items():
            reference = result["rows"][comparator][i]
            if test["correct"] == reference["correct"]:
                continue
            direction = "gained" if test["correct"] else "lost"
            counts[direction] += 1
            if all(r["eos"] and r["answer"] is not None for r in (test, reference)):
                counts[direction + "_both_answered_eos"] += 1
        changes[comparator] = dict(counts)
    return changes


def replay_later_sites(panel, directory):
    scores = read(directory / "scores.json")["rows"]
    output_panel = "fit" if panel == "calibration" else panel
    result = {}
    for kind, rows in scores.items():
        counts = {a: Counter() for a in LEARNED}
        for i, row in rows.items():
            if not row["changed"]:
                continue
            point = read(directory / "selection" / f"{i}.json")["items"][kind]
            at = point["at"]
            warm = read(ROOT / panel / "uniform" / f"{i}.json")["span_token_ids"]
            assert warm[at] == point["warm"] and point["teacher"] != point["warm"]
            keep = row["group"] == "preserve"
            winner = point["warm" if keep else "teacher"]
            loser = point["teacher" if keep else "warm"]
            for a in LEARNED:
                tokens = read(ROOT / output_panel / a / f"{i}.json")["span_token_ids"]
                c = counts[a]
                c["total"] += 1
                if tokens[:at] == warm[:at]:
                    c["same_prefix"] += 1
                    choice = tokens[at] if at < len(tokens) else None
                    c["winner"] += choice == winner
                    c["loser"] += choice == loser
                    c["other_or_eos"] += choice not in (winner, loser)
        result[kind] = {a: dict(c) for a, c in counts.items()}
    return result


def main():
    cfg, plan = map(read, (DESIGN, PLAN))
    by_pool = {p: {q["id"] for q in rows} for p, rows in cfg["panels"].items()}
    assert all(not (by_pool[a] & by_pool[b]) for a, b in combinations(by_pool, 2))
    old_ids = {r["id"] for r in read(OLD / "train.json") if r["kind"] != "c4"}
    assert not (old_ids & (by_pool["calibration"] | by_pool["dev"]))
    traces = {a: read(ROOT / (a + "-train.json")) for a in LEARNED}
    audits = {a: read(ROOT / (a + "-text.json")) for a in LEARNED}
    model_scope = traces["verified"]["scope"]
    observations = sum(cell["verified"] for cell in plan["cells"].values())
    for a, t in traces.items():
        assert t["scope"] == model_scope and t["checkpoint_sha256"] == sha(
            ROOT / (a + ".safetensors")
        )
        assert (
            t["initial_logits_exact"]
            and t["installed_final_logits_exact"]
            and t["warm_sha256"] == cfg["warm_sha256"]
        )
        assert t["plan_sha256"] == sha(PLAN) and t["design_sha256"] == sha(DESIGN)
        assert (
            t["counts"] == traces["verified"]["counts"]
            and t["counts"]["math_ce_positions"] == observations * cfg["epochs"]
        )
        assert (
            audits[a]["checkpoint_sha256"] == t["checkpoint_sha256"]
            and audits[a]["audit"]["cost_equal_to_w8"]
            and audits[a]["audit"]["restored_own_logits_exact"]
        )
    assert sum(model_scope.values()) == 19005440
    old_scores = read(PREVIOUS_ROOT / "new-scores.json")
    prior = read(ROOT / "prior-scores.json")
    for a in BASE:
        assert old_scores["rows"][a] == prior["rows"][a]
    results = {}
    for name, file in (("calibration", CASES), ("dev", ROOT / "dev-forks.json")):
        spec = read(file)
        forced = (
            plan["interventions"]
            if name == "calibration"
            else read(ROOT / "probe-scores.json")["heldout_interventions"]
        )
        cells = {}
        for direction in ("recover", "preserve"):
            qs = [q for q in spec["cases"] if q["group"] == direction]
            warm = direction == "preserve"
            fields = Counter()
            for q in qs:
                i = str(q["id"])
                arms = [spec["base_scores"][a][i] for a in BASE]
                cf = forced[i]
                change = cf["correct"] != warm
                answered = all(r["answer"] is not None for r in [*arms, cf])
                complete = all(r["eos"] for r in [*arms, cf])
                fields["n"] += 1
                fields["changed"] += change
                fields["all_answered_eos"] += answered and complete
                fields["changed_all_answered_eos"] += change and answered and complete
            cells[direction] = dict(fields)
        results[name] = {
            "baseline": {
                a: sum(v["correct"] for v in d.values())
                for a, d in spec["base_scores"].items()
            },
            "same": spec["same"],
            "first_interventions": cells,
        }
    later = read(LATER / "scores.json")
    validated = {
        r["id"] for r in plan["rows"] if r["pool"] == "expansion" and r["verified"]
    }
    pairs = later["supplemental_pairs"]
    extra_ids = {r["id"] for r in pairs} - validated
    confirm = read(ROOT / "dev-scores.json")
    for a in BASE:
        assert confirm["rows"][a] == read(ROOT / "dev-forks.json")["base_scores"][a]
    probed = read(ROOT / "probe-scores.json")["panels"]["fit"]["rows"]
    membership = {a: set(plan["selected"][a]) for a in LEARNED}
    exposure = {}
    for used_verified in (False, True):
        for used_observed in (False, True):
            ids = [
                i
                for i in probed["uniform"]
                if (int(i) in membership["verified"]) == used_verified
                and (int(i) in membership["observed"]) == used_observed
            ]
            exposure[f"verified={used_verified},observed={used_observed}"] = {
                "n": len(ids),
                "arms": {
                    a: {
                        field: sum(probed[a][i][field] for i in ids)
                        for field in ("first", "winner_spontaneous", "correct")
                    }
                    for a in ("uniform", *LEARNED)
                },
            }
    safe_cost = audits["verified"]["audit"]
    out = {
        "basis": {
            "design_sha256": sha(DESIGN),
            "train_plan_sha256": sha(PLAN),
            "pilot_sha256": sha(PILOT),
            "dev_scores_sha256": sha(ROOT / "dev-scores.json"),
            "prior_scores_sha256": sha(ROOT / "prior-scores.json"),
            "probe_scores_sha256": sha(ROOT / "probe-scores.json"),
            "later_scores_sha256": sha(LATER / "scores.json"),
            "dev_later_scores_sha256": sha(ROOT / "dev-later/scores.json"),
        },
        "calibration_and_dev": results,
        "selected_per_arm": observations,
        "overlap": len(
            set(plan["selected"]["verified"]) & set(plan["selected"]["observed"])
        ),
        "terminal_excluded": plan["terminal_excluded"],
        "training_positions": plan["cells"],
        "training_exposure": exposure,
        "trained_parameters": sum(model_scope.values()),
        "counts_per_arm": traces["verified"]["counts"],
        "steps_per_arm": traces["verified"]["steps"],
        "gpu_seconds": {a: t["gpu_seconds"] for a, t in traces.items()},
        "own_cache_restore_exact": all(
            t["audit"]["restored_own_logits_exact"] for t in audits.values()
        ),
        "counted_w8_matrix_cost": safe_cost,
        "later_extra_questions": sorted(extra_ids),
        "later_extra_actions": len(pairs),
        "later_sites_on_learned_trajectories": {
            p: replay_later_sites(p, d)
            for p, d in (("calibration", LATER), ("dev", ROOT / "dev-later"))
        },
        "math": {p: r["correct"] for p, r in (("dev", confirm), ("prior", prior))},
        "paired_math_changes": {
            p: answer_changes(r) for p, r in (("dev", confirm), ("prior", prior))
        },
    }
    save(ROOT / "report.json", out)
    print(out["math"], flush=True)


if __name__ == "__main__":
    main()
