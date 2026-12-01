"""Evaluate flanking-layer distillation on the two registered Gemma GSM8K panels."""

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from answer_recovery import (
    answer_key,
    automatic,
    checked_reading,
    jsonlines,
    question_texts,
)

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results/flank-matrix"
PANELS = ("primary", "replication")
# (removed indices, left-only, right-only, joint). Names without "flank" are historical arms.
ROWS = {
    "15–19": ("flank15-before", "drop15-cycle", "flank15-both"),
    "20–24": ("drop20-cycle-prev", "drop20-cycle", "flank20-both"),
    "25–29": ("flank25-before", "drop25-cycle", "flank25-both"),
    "30–34": ("drop30-cycle", None, None),
    "15–24": ("flank15-24-before", "front-cycle", "flank15-24-both"),
    "19–24": ("flank19-before", "single19", "flank19-both"),
    "20–24 + 30–34": ("flank20tail-before", "two20-tail", "flank20tail-both"),
    "19–24 + 30–34": ("flank19tail-before", "literal19-tail", "flank19tail-both"),
    "15–24 + 30–34": ("flank3-before", "three15-tail", "flank3-both"),
}
ARMS = [a for row in ROWS.values() for a in row if a and a.startswith("flank")] + [
    "flank20-split5"
]


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def register():
    from dataclasses import asdict

    from fixed_depth import FRONT_LAYOUTS

    previous = read(ROOT / "results/three-cycles/study.json")
    study = {
        **{p + "_ids": previous[p + "_ids"] for p in PANELS},
        "comparisons": ROWS,
        "new_arms": {a: asdict(FRONT_LAYOUTS[a]) for a in ARMS},
        "extra_control": "flank20-split5 trains 17,18 and 27,28,29 (4 sliding, 1 full).",
        "layer14": "Only the existing FFN after the last KV write is trainable. All persistent writers stay native.",
        "design": "Left/right of first removed span. For split masks the middle survivor also precedes the deleted tail.",
        "training": "Same mixed corpus, native initialization, seed, original per-mask wave order and loss boundary, 4982 AdamW updates. Both sides jointly optimized at every step.",
        "evaluation": "Native prefill, fixed greedy decode, 1024 tokens, 96 primary on 4090 and 48 disjoint repeats on MI250. Same frozen gold-blind numeric or complete-expression scoring as three-cycles.",
    }
    path = RUN / "study.json"
    if path.exists() and read(path) != json.loads(json.dumps(study)):
        raise ValueError("Study definition differs from the saved version")
    save(path, study)


def output(panel, arm):
    return RUN / (("" if panel == "primary" else "rep-") + arm + ".json")


def worker(panel, after):
    study = read(RUN / "study.json")
    ids = study[panel + "_ids"]
    folder = RUN / "shards" / panel
    folder.mkdir(parents=True, exist_ok=True)
    if after:
        while not (RUN / (after + "-mixed") / "training.json").exists():
            time.sleep(5)
        time.sleep(5)
    shards = 12 if panel == "primary" else 8
    for_cycle = [(a, k) for a in ARMS for k in range(shards)]
    while True:
        pending = False
        for arm, k in for_cycle:
            dest = folder / f"{arm}.{k}.json"
            if dest.exists() or output(panel, arm).exists():
                continue
            pending = True
            model = RUN / (arm + "-mixed")
            if not (model / "training.json").exists():
                continue
            lock = dest.with_suffix(".lock")
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            try:
                if dest.exists():
                    continue
                qids = dest.with_suffix(".ids")
                save(qids, ids[k::shards])
                cmd = [
                    sys.executable,
                    str(ROOT / "check_trained_decode.py"),
                    str(model),
                    "--model",
                    str(ROOT / "models/gemma-4-E2B-it"),
                    "--mode",
                    "fixed",
                    "--question-ids",
                    str(qids),
                    "--output",
                    str(dest),
                    "--max-new-tokens",
                    "1024",
                ]
                if panel == "replication":
                    cmd += [
                        "--gsm8k",
                        str(ROOT / "data/benchmarks/gsm8k/gsm8k-test.arrow"),
                    ]
                else:
                    cmd.append("--offload-media")
                with dest.with_suffix(".log").open("w") as log:
                    subprocess.run(
                        cmd, check=True, stdout=log, stderr=subprocess.STDOUT
                    )
            finally:
                lock.rmdir()
            break
        else:
            if not pending:
                return
            time.sleep(6)


def merge(panel):
    ids = read(RUN / "study.json")[panel + "_ids"]
    shards = 12 if panel == "primary" else 8
    for arm in ARMS:
        dest = output(panel, arm)
        paths = [RUN / "shards" / panel / f"{arm}.{k}.json" for k in range(shards)]
        if dest.exists() or not all(p.is_file() for p in paths):
            continue
        parts = [read(p) for p in paths]
        records = {}
        for k, part in enumerate(parts):
            assert part["prefill"] == "native" and part["max_new_tokens"] == 1024
            assert ("4090" if panel == "primary" else "MI250") in part["execution"][
                "gpu"
            ]
            assert [int(r["id"]) for r in part["records"]] == ids[k::shards]
            for r in part["records"]:
                assert set(r["modes"]) == {"fixed"}
                records[int(r["id"])] = r
        assert set(records) == set(ids)
        data = {
            **parts[0],
            "study_arm": arm,
            "questions": len(ids),
            "records": [records[i] for i in ids],
        }
        for key in ("correct", "strict_final_correct"):
            data[key] = {"fixed": sum(d[key]["fixed"] for d in parts)}
        data["execution"] = {**data["execution"], "shards": shards}
        save(dest, data)


def new_responses(partial):
    for panel in PANELS:
        for arm in ARMS:
            path = output(panel, arm)
            paths = (
                [path]
                if path.exists() or not partial
                else sorted((RUN / "shards" / panel).glob(arm + ".*.json"))
            )
            for part in paths:
                for row in read(part)["records"]:
                    mode = row["modes"]["fixed"]
                    yield (
                        panel,
                        arm,
                        int(row["id"]),
                        row["gold"],
                        mode,
                        answer_key(row["id"], mode["text"]),
                    )


def previous_readings():
    old = {}
    for previous in ("early-cycles", "three-cycles"):
        for r in jsonlines(ROOT / "results" / previous / "blind-readings.jsonl"):
            old[r["id"]] = r
    return old


def blind(batch):
    previous = previous_readings()
    folder = RUN / "review"
    folder.mkdir(exist_ok=True)
    assigned = {r["id"] for f in folder.glob("*-input.jsonl") for r in jsonlines(f)}
    qpath = Path(
        read(ROOT / "results/front-three/data.json")["sources"]["gsm8k"]["path"]
    )
    questions = question_texts(qpath)
    waiting = {}
    for _, _, qid, _, mode, key in new_responses(True):
        if (
            key not in previous
            and key not in assigned
            and automatic(mode["text"]) is None
        ):
            waiting[key] = {
                "id": key,
                "question": questions[qid],
                "output": mode["text"],
            }
    for n, name in enumerate(("luna", "math", "text")):
        with (folder / f"{batch}-{name}-input.jsonl").open("x") as f:
            for key in sorted(waiting)[n::3]:
                print(json.dumps(waiting[key], ensure_ascii=False), file=f)
    print(len(waiting))


def historical():
    old = {}
    relevant = {
        "full35",
        *(a for sides in ROWS.values() for a in sides if a and a not in ARMS),
    }
    for past in ("early-cycles", "three-cycles"):
        with (ROOT / "results" / past / "recovered-answers.csv").open() as f:
            for r in csv.DictReader(f):
                if r["panel"] in PANELS and r["arm"] in relevant:
                    key = (r["panel"], r["arm"], int(r["question_id"]))
                    old[key] = {
                        "answer": r["model_answer"] or None,
                        "gold": r["gold"],
                        "basis": r["basis"],
                    }
    return old


def verify_cache(model, arm):
    import torch
    from safetensors.torch import load_file

    from experiment import PROMPT, cache_equal, shared_equal
    from fixed_depth import FRONT_LAYOUTS, FixedPath
    from gemma_depth import GemmaDepth

    group_dir = RUN / (arm + "-mixed")
    probe, tokenizer = GemmaDepth.load(model, "cuda:0", "sdpa")
    group = FixedPath(probe, FRONT_LAYOUTS[arm])
    if group.donor_ffn not in group.layout.students:
        raise ValueError("Expected a trained FFN on the last KV writer")
    student = group.frozen_student(load_file(str(group_dir / "student.safetensors")))
    window = probe.text.config.sliding_window
    ids = tokenizer(PROMPT * 80, return_tensors="pt").input_ids.to(probe.device)
    steps = []
    with torch.inference_mode():
        for prefix in (32, window - 2):
            native = probe.forward(ids[:, :prefix])
            with group.fixed(student):
                adapted = probe.forward(ids[:, :prefix])
            for i in range(6):
                token = ids[:, prefix + i : prefix + i + 1]
                native = probe.forward(token, cache=native.past_key_values)
                if i in (2, 5):
                    adapted = probe.forward(token, cache=adapted.past_key_values)
                else:
                    with group.fixed(student):
                        adapted = probe.forward(token, cache=adapted.past_key_values)
                kv = cache_equal(native.past_key_values, adapted.past_key_values)
                donor = shared_equal(native.shared_kv_states, adapted.shared_kv_states)
                same = torch.equal(native.logits, adapted.logits)
                if not kv or not donor or (i in (2, 5) and not same):
                    raise RuntimeError(
                        "Writer cache or restored full-depth logits diverged"
                    )
                steps.append(
                    {
                        "prefix": prefix,
                        "step": i,
                        "restored": i in (2, 5),
                        "native_cache": kv,
                        "native_shared_kv": donor,
                        "native_logits": same,
                    }
                )
    save(group_dir / "cache-check.json", {"sliding_window": window, "steps": steps})


def score():
    old = historical()
    readings = previous_readings()
    for file in sorted((RUN / "review").glob("*-output.jsonl")):
        allowed = {
            r["id"]
            for r in jsonlines(file.with_name(file.name.replace("-output", "-input")))
        }
        for r in jsonlines(file):
            if r["id"] not in allowed:
                raise ValueError(f"Unknown response {r['id']}")
            readings[r["id"]] = {**r, "source": "blind_luna"}
    adjudications = RUN / "reading-adjudications.jsonl"
    if adjudications.exists():
        for r in jsonlines(adjudications):
            readings[r["id"]] = {**r, "source": "blind_adjudication"}
    answers = {}
    for panel, arm, qid, gold, mode, k in new_responses(False):
        v = readings.get(k) or automatic(mode["text"])
        if v is None:
            raise ValueError(f"Missing review {k}")
        entry = {
            "id": k,
            **checked_reading({"id": k, **v}, mode["text"]),
            "source": v.get("source", "rule"),
        }
        answers[k] = entry
        old[panel, arm, qid] = {**entry, "gold": gold}
    with (RUN / "blind-readings.jsonl").open("w") as f:
        for k in sorted(answers):
            print(json.dumps(answers[k], ensure_ascii=False), file=f)
    counts, paired = {}, {}
    correct = {}
    study = read(RUN / "study.json")
    with (RUN / "recovered-answers.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "panel",
                "arm",
                "question_id",
                "answer",
                "gold",
                "basis",
                "correct",
                "teacher_agreement",
                "response_id",
            )
        )
        for (panel, arm, qid), row in old.items():
            val = Fraction(row["answer"]) if row["answer"] is not None else None
            gold = Fraction(row["gold"])
            teacher = old[panel, "full35", qid]
            assert gold == Fraction(teacher["gold"])
            same = (
                val is not None
                and teacher["answer"] is not None
                and val == Fraction(teacher["answer"])
            )
            ok = val == gold
            counts.setdefault(panel, {}).setdefault(arm, Counter()).update(
                n=1, correct=ok, agreement=same, extracted=val is not None
            )
            correct[panel, arm, qid] = ok
            w.writerow(
                (
                    panel,
                    arm,
                    qid,
                    val,
                    gold,
                    row["basis"],
                    int(ok),
                    int(same),
                    row.get("id", ""),
                )
            )
    from scipy.stats import binomtest

    for panel in PANELS:
        ids = study[panel + "_ids"]
        assert all(v["n"] == len(ids) for v in counts[panel].values())
        paired[panel] = {}
        for mask, (left, right, both) in ROWS.items():
            if not both:
                continue
            pairs = [(both, left), (both, right)]
            if mask == "20–24":
                pairs += [("flank20-split5", a) for a in (left, right, both)]
            for test, control in pairs:
                gain = sum(
                    correct[panel, test, i] and not correct[panel, control, i]
                    for i in ids
                )
                loss = sum(
                    correct[panel, control, i] and not correct[panel, test, i]
                    for i in ids
                )
                paired[panel][test + " vs " + control] = {
                    "gained": gain,
                    "lost": loss,
                    "net": gain - loss,
                    "paired_p_two_sided_unadjusted": binomtest(gain, gain + loss).pvalue
                    if gain + loss
                    else 1,
                }
    corpus = read(ROOT / "results/front-three/data.json")
    with (RUN / "matrix.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            (
                "removed",
                "side",
                "arm",
                "depth",
                "trainable_indices",
                "hidden_loss_boundaries",
                "parameters",
                "training_hardware",
                "steps",
                "targets",
                "primary_correct_96",
                "primary_agreement_96",
                "replication_correct_48",
                "replication_agreement_48",
                "checkpoint",
            )
        )
        for mask, sides in ROWS.items():
            cells = list(zip(("before", "after", "both"), sides, strict=True))
            if mask == "20–24":
                cells.append(("both_same_parameter_count", "flank20-split5"))
            for side, arm in cells:
                if not arm:
                    continue
                dirs = (
                    RUN,
                    *(
                        ROOT / "results" / d
                        for d in (
                            "early-cycles",
                            "whole-block",
                            "front-three",
                            "three-cycles",
                        )
                    ),
                )
                paths = [
                    d / (arm + "-mixed")
                    for d in dirs
                    if (d / (arm + "-mixed") / "training.json").exists()
                ]
                if len(paths) != 1:
                    raise ValueError(f"Ambiguous or missing checkpoint for {arm}")
                folder = paths[0]
                reg, train = (
                    read(folder / "registration.json"),
                    read(folder / "training.json"),
                )
                cfg = reg["fixed_path"]
                assert (
                    cfg["data_sha256"] == corpus["corpus_sha256"]
                    and train["steps"] == 4982
                )
                assert (
                    train["documents"] == 9964 and train["vocabulary_targets"] == 812746
                )
                indices = " ".join(
                    "14(FFN)" if i == 14 else str(i) for i in cfg["students"]
                )
                results = [
                    counts[p][arm][k] for p in PANELS for k in ("correct", "agreement")
                ]
                table.writerow(
                    (
                        mask,
                        side,
                        arm,
                        cfg["depth"],
                        indices,
                        " ".join(map(str, cfg["boundaries"])),
                        train["trainable_parameters"],
                        reg["runtime"]["hardware"],
                        train["steps"],
                        train["vocabulary_targets"],
                        *results,
                        folder.relative_to(ROOT),
                    )
                )
    save(
        RUN / "math-summary.json",
        {"counts": counts, "paired": paired, "comparisons": ROWS},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["register", "worker", "merge", "blind", "score", "verify-cache"],
    )
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--after")
    parser.add_argument("--batch")
    parser.add_argument("--model", type=Path, default=ROOT / "models/gemma-4-E2B-it")
    parser.add_argument("--arm", choices=ARMS)
    opt = parser.parse_args()
    if opt.action == "register":
        register()
    elif opt.action == "worker":
        worker(opt.panel, opt.after)
    elif opt.action == "merge":
        merge(opt.panel)
    elif opt.action == "blind":
        blind(opt.batch)
    elif opt.action == "verify-cache":
        verify_cache(opt.model, opt.arm)
    else:
        score()
