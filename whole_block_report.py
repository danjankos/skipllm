"""Score the paired GSM8K interventions on the two final shared-KV cycles."""

import json
from decimal import Decimal
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from check_trained_decode import WORKED_INSTRUCTION, worked_final_number
from depth_study import read_rows
from experiment import ROOT, write_json
from front_three_data import MODEL
from front_three_report import paired
from teacher_rollouts import digest
from whole_block import ARMS

RUN = ROOT / "results/whole-block"
OLD = ROOT / "results/adaptive-29"


def score(files, ids, gpu, teacher):
    answers, correct, stats, lengths = {}, {}, {}, {}
    gold = None
    for name, path in files.items():
        data = json.loads(path.read_text())
        rows = data["records"]
        if not (
            data["instruction"] == WORKED_INSTRUCTION
            and data["max_new_tokens"] == 1024
            and [int(r["id"]) for r in rows] == ids
            and gpu in data["execution"]["gpu"]
        ):
            raise ValueError(f"Evaluation setup differs for {name}")
        ref = {int(r["id"]): Decimal(r["gold"]) for r in rows}
        if gold is not None and ref != gold:
            raise ValueError(f"Different reference answers for {name}")
        gold = ref
        if name in ARMS:
            arm = ARMS[name]
            meta = data["ablation"]
            if (
                meta["name"] != name
                or tuple(meta["skipped"]) != arm.skipped
                or tuple(meta["distilled"]) != arm.distilled
                or meta.get("muted_residual") != arm.muted_residual
            ):
                raise ValueError(f"Intervention mismatch for {name}")
        preds = [next(iter(r["modes"].values())) for r in rows]
        lengths[name] = {i: m["steps"] for i, m in zip(ids, preds, strict=True)}
        answers[name] = {
            i: worked_final_number(m["text"]) if m["eos"] else None for i, m in zip(ids, preds, strict=True)
        }
        correct[name] = {i: a == gold[i] for i, a in answers[name].items()}
        stats[name] = {
            "correct": sum(correct[name].values()),
            "n": len(ids),
            "eos": sum(m["eos"] for m in preds),
            "valid": sum(a is not None for a in answers[name].values()),
            "mean_steps": mean(m["steps"] for m in preds),
            "same_final_as_native": sum(
                a is not None and a == answers[teacher][i] for i, a in answers[name].items()
            ),
        }
    predictions = [
        {
            "id": i,
            "gold": str(gold[i]),
            "final": {n: str(a[i]) if a[i] is not None else None for n, a in answers.items()},
            "decode_steps": {n: v[i] for n, v in lengths.items()},
        }
        for i in ids
    ]
    return {"counts": stats, "final_answers": predictions}, correct


def compare(correct, pairs):
    return {
        f"{candidate}_vs_{baseline}": paired(correct[baseline], correct[candidate])
        for baseline, candidate in pairs
    }


def window_checks(primary, correct):
    # A decode with p prompt tokens and s steps has last query length p+s-1, including the current token.
    source = json.loads((ROOT / "results/front-three/data.json").read_text())["sources"]["gsm8k"]
    dataset = Path(source["path"])
    if not dataset.is_file():
        dataset = ROOT / "data/benchmarks/gsm8k/gsm8k-test.arrow"
    if digest(dataset) != source["sha256"]:
        raise ValueError("Evaluation questions differ from the registered source")
    rows = read_rows(dataset)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    window = json.loads((MODEL / "config.json").read_text())["text_config"]["sliding_window"]
    samples = primary["final_answers"]
    for r in samples:
        content = rows[r["id"]]["question"] + "\n" + WORKED_INSTRUCTION
        r["prompt_tokens"] = len(
            tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
        )
    checks = {}
    for base, candidate in (("full35", "fa29"), ("full35", "fa34"), ("sw25", "zero25"), ("sw30", "zero30")):
        eligible = [
            r["id"]
            for r in samples
            if r["prompt_tokens"] + max(r["decode_steps"][base], r["decode_steps"][candidate]) - 1 <= window
        ]
        checks[f"{candidate}_vs_{base}"] = {
            "both_within_window": len(eligible),
            "lost_within_window": [i for i in eligible if correct[base][i] and not correct[candidate][i]],
            "gained_within_window": [i for i in eligible if not correct[base][i] and correct[candidate][i]],
        }
    return {
        "window": window,
        "teacher_within_window": sum(
            r["prompt_tokens"] + r["decode_steps"]["full35"] - 1 <= window for r in samples
        ),
        "pairs": checks,
    }


def main():
    study = json.loads((RUN / "study.json").read_text())
    main_files = {k: OLD / f"{k}.json" for k in ("full35", "fixed29", "static32")}
    main_files.update(
        {k: RUN / f"{k}.json" for k in [*study["frozen_96"], *study["trained_96"], *study["warm_96"]]}
    )
    primary, primary_correct = score(main_files, study["ids"], "4090", "full35")
    primary["window_checks"] = window_checks(primary, primary_correct)
    primary["paired"] = compare(
        primary_correct,
        [
            ("fixed29", "other32"),
            ("fixed29", "static32"),
            ("other32", "static32"),
            ("static32", "full35"),
            ("other32", "full35"),
            ("full35", "sw25"),
            ("full35", "sw30"),
            ("sw30", "sw25"),
            ("full35", "fa29"),
            ("full35", "fa34"),
            ("sw25", "zero25"),
            ("sw30", "zero30"),
            ("fa29", "zero25"),
            ("fa34", "zero30"),
            ("zero25", "zero30"),
            ("zero25", "drop25-cycle"),
            ("zero30", "drop30-cycle"),
            ("drop25-cycle", "drop30-cycle"),
            ("static32", "drop25-cycle"),
            ("static32", "drop30-cycle"),
            ("full35", "drop25-cycle"),
            ("full35", "drop30-cycle"),
            ("fixed29", "mixedzero25"),
            ("fixed29", "mixedzero30"),
            ("mixedzero25", "mixed-drop25"),
            ("mixedzero30", "mixed-drop30"),
            ("fixed29", "mixed-drop25"),
            ("fixed29", "mixed-drop30"),
            ("mixed-drop25", "mixed-drop30"),
        ],
    )
    diag_files = {k: RUN / f"{k}.json" for k in ("base35", "base29", "base32", *study["frozen_32"])}
    diagnostics, diag_correct = score(diag_files, study["diagnostic_ids"], "MI250", "base35")
    diagnostics["paired"] = compare(
        diag_correct,
        [
            ("base29", "native28only"),
            ("base29", "allAstudent28"),
            ("native28only", "base32"),
            ("allAstudent28", "base32"),
            *(("base32", k) for k in study["frozen_32"] if k.startswith(("omit", "mute"))),
        ],
    )
    replication_study = json.loads((RUN / "replication.json").read_text())
    rep_ids = replication_study["ids"]
    if len(set(rep_ids)) != 48 or set(rep_ids).intersection(replication_study["excluded_test_ids"]):
        raise ValueError("Replication panel is not independent")
    replication, rep_correct = score(
        {k: RUN / f"rep-{k}.json" for k in replication_study["arms"]}, rep_ids, "MI250", "base35"
    )
    replication["paired"] = compare(
        rep_correct,
        [
            ("drop25-cycle", "drop30-cycle"),
            ("base32", "drop25-cycle"),
            ("base32", "drop30-cycle"),
            ("base32", "omit26"),
            ("base32", "omit27"),
            ("omit26", "omit27"),
            ("base29", "mixed-drop25"),
            ("base29", "mixed-drop30"),
            ("mixed-drop25", "mixed-drop30"),
        ],
    )
    prefill = {}
    for name in (*study["trained_96"], *study["warm_96"]):
        native = json.loads((RUN / f"rep-{name}.json").read_text())
        pruned = json.loads((RUN / f"prefill-{name}.json").read_text())
        if pruned["prefill"] != "path" or native.get("prefill", "native") != "native":
            raise ValueError("Prefill comparison requires different prefix paths")
        refs = native["records"][:8]
        if [int(r["id"]) for r in pruned["records"]] != rep_ids[:8]:
            raise ValueError("Prefill verification panel mismatch")
        for base, other in zip(refs, pruned["records"], strict=True):
            a, b = base["modes"]["fixed"], other["modes"]["fixed"]
            if any(a[k] != b[k] for k in ("text", "steps", "eos")):
                raise ValueError(f"Pruned prefill changed generation for {name} on {base['id']}")
        prefill[name] = {"ids": rep_ids[:8], "identical_text_steps_eos": len(refs)}
    training = {}
    for family, depth, steps in (("trained_96", 30, 4982), ("warm_96", 27, 1536)):
        budgets = set()
        for key in study[family]:
            arm = RUN / (f"{key}-mixed" if depth == 30 else key)
            reg = json.loads((arm / "registration.json").read_text())["fixed_path"]
            log = json.loads((arm / "training.json").read_text())
            if key != reg["layout"] or reg["depth"] != depth or log["steps"] != steps:
                raise ValueError(f"Training mismatch for {key}")
            training[key] = {**reg, **log}
            budgets.add((reg["data_sha256"], log["trainable_parameters"], log["vocabulary_targets"]))
        if len(budgets) != 1:
            raise ValueError(f"Unequal training budgets in {family}")
    write_json(
        RUN / "math-results.json",
        {
            "primary": primary,
            "diagnostics": diagnostics,
            "replication": replication,
            "prefill": prefill,
            "training": training,
        },
    )
    for section in (primary, diagnostics, replication):
        for name, v in section["counts"].items():
            print(name, v["correct"], v["same_final_as_native"], v["eos"], v["n"])


if __name__ == "__main__":
    main()
