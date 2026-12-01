"""Compare removal of the first two shared-KV cycles against the prior late-cycle results."""

import json

from experiment import ROOT, write_json
from teacher_rollouts import digest
from whole_block_report import compare, score

RUN = ROOT / "results/early-cycles"
LATE = ROOT / "results/whole-block"
FRONT = ROOT / "results/front-three"


def training_records(study):
    records = {}
    previous = {
        k: {"skip": [i, i + 4], "tune": [j, j + 4], "depth": 30}
        for k, i, j in (("drop25-cycle", 25, 30), ("drop30-cycle", 30, 25))
    }
    budgets = set()
    for name, spec in (study["trained"] | previous).items():
        root = LATE if name in previous else FRONT if name == "front-cycle" else RUN
        path = root / f"{name}-mixed"
        layout = json.loads((path / "registration.json").read_text())["fixed_path"]
        result = json.loads((path / "training.json").read_text())
        removed = [i for wave in layout["waves"] for i in wave]
        expected_removed = list(range(spec["skip"][0], spec["skip"][1] + 1))
        expected_tuned = list(range(spec["tune"][0], spec["tune"][1] + 1))
        if not (
            layout["layout"] == name
            and removed == expected_removed
            and layout["students"] == expected_tuned
            and layout["boundaries"] == ([29] if name == "front-cycle" else [34])
            and layout["depth"] == spec["depth"]
            and result["steps"] == 4982
            and result["weights_sha256"] == digest(path / "student.safetensors")
        ):
            raise ValueError(f"Unexpected trained model for {name}")
        budgets.add(
            (
                layout["data_sha256"],
                result["steps"],
                result["documents"],
                result["vocabulary_targets"],
                result["trainable_parameters"],
                layout["peak_lr"],
                layout["anneal_updates"],
                layout["seed"],
            )
        )
        records[name] = {"run": str(path.relative_to(ROOT)), "layout": layout, **result}
    if len(budgets) != 1:
        raise ValueError("Training budgets differ between placements")
    return records


def panel(study, primary):
    name = "primary" if primary else "replication"
    prefix = "" if primary else "rep-"
    ids = study[name + "_ids"]
    old_ids = json.loads((LATE / ("question-ids.json" if primary else "replication-ids.json")).read_text())
    if ids != old_ids or len(set(ids)) != (96 if primary else 48):
        raise ValueError("Question IDs differ from the previous placement comparison")
    files = {"full35": ROOT / "results/adaptive-29/full35.json" if primary else LATE / "rep-base35.json"}
    late = ["drop25-cycle", "drop30-cycle"]
    if primary:
        late += ["zero25", "zero30"]
    files.update({k: LATE / f"{prefix}{k}.json" for k in late})
    arms = [*study["raw"], *study["trained"]]
    if not primary:
        arms.extend(study["replication_component_controls"])
    for k in arms:
        path = RUN / f"{prefix}{k}.json"
        data = json.loads(path.read_text())
        if not (
            data.get("study_arm") == k
            and data["prefill"] == "native"
            and all(set(r["modes"]) == {"fixed"} for r in data["records"])
        ):
            raise ValueError(f"Wrong path or prefill for {name}/{k}")
        files[k] = path
    results, correct = score(files, ids, "4090" if primary else "MI250", "full35")
    pairs = [
        ("zero15", "drop15-cycle"),
        ("zero20", "drop20-cycle"),
        ("zero20", "drop20-cycle-prev"),
        ("zero15-24", "front-cycle"),
        ("drop20-cycle-prev", "drop20-cycle"),
        ("drop15-cycle", "drop20-cycle"),
        ("drop15-cycle", "drop30-cycle"),
        ("drop20-cycle", "drop30-cycle"),
        ("drop20-cycle-prev", "drop30-cycle"),
        ("drop15-cycle", "front-cycle"),
        ("drop20-cycle", "front-cycle"),
    ]
    if not primary:
        pairs += [
            ("full35", "sw15"),
            ("full35", "fa19"),
            ("sw15", "zero15"),
            ("full35", "sw20"),
            ("full35", "fa24"),
            ("sw20", "zero20"),
            ("fa24", "fa19"),
            ("sw20", "sw15"),
        ]
    results["paired"] = compare(correct, pairs)
    return results


def main():
    study = json.loads((RUN / "study.json").read_text())
    if set(study["primary_ids"]) & set(study["replication_ids"]):
        raise ValueError("Evaluation panels overlap")
    cache = json.loads((RUN / "verified-cache.json").read_text())
    if not (
        cache["first_shared_index"] == 15
        and cache["kv_donors"] == {"sliding_attention": 13, "full_attention": 14}
    ):
        raise ValueError("Unexpected KV donor placement")
    for name in study["raw"]:
        prefill_check = cache["prefill_checks"][name]
        trace = cache["trace"]
        steps = [i for i, row in enumerate(trace) if row["path"] == name]
        if not steps or steps[-1] + 1 >= len(trace):
            raise ValueError(f"Missing decode or recovery check for {name}")
        restored = trace[steps[-1] + 1]
        if not (
            prefill_check["equal_kv"]
            and all(trace[i]["equal_kv"] for i in steps)
            and restored["path"] == "full"
            and restored["equal_kv"]
            and restored["equal_to_full_logits"]
        ):
            raise ValueError(f"Cache or full-depth recovery differs for {name}")
    report = {
        "primary": panel(study, True),
        "replication": panel(study, False),
        "training": training_records(study),
        "cache_check": "verified-cache.json",
    }
    prefill = {}
    for arm in study["trained"]:
        reference = json.loads((RUN / f"rep-{arm}.json").read_text())["records"][:4]
        pruned = json.loads((RUN / f"prefill-{arm}.json").read_text())
        if (
            pruned["prefill"] != "path"
            or [int(r["id"]) for r in pruned["records"]] != study["replication_ids"][:4]
        ):
            raise ValueError(f"Unexpected prefill panel for {arm}")
        for left, right in zip(reference, pruned["records"], strict=True):
            a, b = left["modes"]["fixed"], right["modes"]["fixed"]
            if any(a[k] != b[k] for k in ("text", "steps", "eos")):
                raise ValueError(f"Prefix removal changed the answer on {arm}, question {right['id']}")
        prefill[arm] = {"identical_full_text_steps_eos": len(reference), "ids": study["replication_ids"][:4]}
    report["path_prefill"] = prefill
    write_json(RUN / "math-results.json", report)
    for key in ("primary", "replication"):
        for arm, values in report[key]["counts"].items():
            print(key, arm, values["correct"], values["same_final_as_native"], values["eos"], values["n"])


if __name__ == "__main__":
    main()
