"""Reconstruct the original training prompts and save exact frozen-W8 calibration rollouts."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from depth_study import read_rows
from writer_followup import greedy_decode, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import chat_ids, data, load
from writer_trial import conditional

DESIGN = RUN / "ridge-design.json"
ROLLOUT = RUN / "ridge-rollouts"


def prepare():
    from transformers import AutoTokenizer

    from writer_placement import MODEL

    train = data()["train"]
    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    dev = read(RUN / "online-pulse-design.json")["panel"]
    panel = []
    for row in train:
        if row["source"] != "gsm8k-train":
            continue
        i = row["id"]
        prompt = chat_ids(tok, source[i]["question"])
        assert (
            prompt + tok.encode(source[i]["answer"], add_special_tokens=False)
            == row["ids"]
        )
        slot = len(panel) * 13 % 32
        panel.append(
            {
                "id": i,
                "ids": prompt,
                "site": "local" if slot < 20 else "diamond" if slot < 31 else "x570",
            }
        )
    assert (
        len(panel) == 384
        and len(dev) == 256
        and {q["id"] for q in panel}.isdisjoint(q["id"] for q in dev)
    )
    sha = hashlib.sha256(json.dumps(train, sort_keys=True).encode()).hexdigest()
    assert sha == read(RUN / "target23" / "training.json")["data_sha256"]
    obj = {
        "train_sha256": sha,
        "dev_sha256": hashlib.sha256(
            (RUN / "online-pulse-design.json").read_bytes()
        ).hexdigest(),
        "rollouts": panel,
        "banks": [21, 22, 23],
        "ridge_factor": 0.01,
        "protocol": "Fit normalized native writer inputs from the actual normalized W8 entry-20 inputs at banks 21/22/23, using a bank-specific ridge penalty on deviation from identity; lambda=0.01 times mean Gram diagonal. Fold the fitted map into existing GDN K/V,a,b rows or Attention K/V only. Keep Q and readers frozen. Compare human-reference vs actual W8-generated histories on the same 384 original math training questions, using identical 384 C4 sequences, equal prompt weights and equal total answer weight per question. Student outputs are not correctness-filtered. Each deployed arm uses fixed W8, 24 layers, no oracle or routing. Primary comparisons vs W8 on the existing random 256-question development panel and between calibrations at all three banks. Secondary bank-group ablations. All generated histories capped at 2048; no reserved confirmation questions.",
    }
    if DESIGN.exists() and read(DESIGN) != obj:
        raise ValueError("Frozen ridge design changed")
    save(DESIGN, obj)


def worker(site):
    model, tok = load()
    ROLLOUT.mkdir(exist_ok=True)
    with route(model, W8, 24):
        for row in read(DESIGN)["rollouts"]:
            if row["site"] != site:
                continue
            f = ROLLOUT / f"{row['id']}.json"
            if f.exists():
                continue
            with f.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not f.exists():
                    r = greedy_decode(
                        model,
                        tok,
                        row,
                        lambda ids, cache: conditional(model, ids, cache),
                        max_new_tokens=2048,
                        record_span=(0, 2048),
                    )
                    assert len(r["span_token_ids"]) == r["steps"] - int(r["eos"])
                    assert (
                        hashlib.sha256(str(r["span_token_ids"]).encode()).hexdigest()
                        == r["generated_ids_sha256"]
                    )
                    save(
                        f, {k: v for k, v in r.items() if k != "text"} | {"site": site}
                    )


def calibration_examples():
    from transformers import AutoTokenizer

    from answer_recovery import answer_key
    from writer_placement import MODEL

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    for q in read(DESIGN)["rollouts"]:
        i = q["id"]
        row = read(ROLLOUT / f"{i}.json")
        assert (
            row["id"] == i
            and hashlib.sha256(str(row["span_token_ids"]).encode()).hexdigest()
            == row["generated_ids_sha256"]
        )
        row["text"] = tok.decode(row["span_token_ids"], skip_special_tokens=True)
        key = answer_key(f"qwen-retention-train-{i}", row["text"])
        yield (
            {**q, "question": source[i]["question"]},
            row,
            key,
            source[i]["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
        )


def calibration_score():
    from fractions import Fraction

    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    blind = blind_readings()
    rows = {}
    for q, r, key, gold in calibration_examples():
        a = blind.get(key) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + key)
        rows[q["id"]] = {
            "answer": a["answer"],
            "gold": gold,
            "correct": a["answer"] is not None
            and Fraction(a["answer"]) == Fraction(gold),
            "eos": r["eos"],
            "tokens": len(r["span_token_ids"]),
            "key": key,
        }
    assert len(rows) == 384
    save(
        RUN / "ridge-calibration-answers.json",
        {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows.values()),
            "truncated": sum(not r["eos"] for r in rows.values()),
            "correct_among_truncated": sum(
                r["correct"] and not r["eos"] for r in rows.values()
            ),
            "rows": rows,
        },
    )


MISSES = RUN / "ridge-miss-design.json"
TEACHER = RUN / "ridge-teacher-misses"


def select_misses():
    chart = RUN / "ridge-calibration-answers.json"
    scored = read(chart)["rows"]
    panel = [q for q in read(DESIGN)["rollouts"] if not scored[str(q["id"])]["correct"]]
    save(
        MISSES,
        {
            "panel": panel,
            "w8_answers_sha256": hashlib.sha256(chart.read_bytes()).hexdigest(),
            "protocol": "After both frozen calibrations, independently generate a native W0 answer on every math training question W8 missed. Same original hardware, prompt and 2048-token cap. Count the pool of verified native corrective trajectories available without sampling. No evaluation questions or refitting.",
        },
    )


def native_misses(site):
    model, tok = load()
    TEACHER.mkdir(exist_ok=True)
    for q in read(MISSES)["panel"]:
        if q["site"] != site:
            continue
        f = TEACHER / f"{q['id']}.json"
        if f.exists():
            continue
        with f.with_suffix(".claim").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not f.exists():
                r = greedy_decode(
                    model,
                    tok,
                    q,
                    lambda ids, cache: conditional(model, ids, cache),
                    max_new_tokens=2048,
                    record_span=(0, 2048),
                )
                save(f, {**r, "site": site, "arm": "W0", "depth": 24})


def native_examples(partial=False):
    from answer_recovery import answer_key

    bank = {q["id"]: q for q in read(MISSES)["panel"]}
    for q, _, _, gold in calibration_examples():
        i = q["id"]
        if i not in bank:
            continue
        f = TEACHER / f"{i}.json"
        if partial and not f.exists():
            continue
        r = read(f)
        assert (r["id"], r["arm"], r["depth"], r["site"]) == (i, "W0", 24, q["site"])
        assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]] in r[
            "gpu"
        ]
        assert len(r["span_token_ids"]) == r["steps"] - int(r["eos"]) and (
            r["eos"] or r["steps"] == 2048
        )
        assert (
            hashlib.sha256(str(r["span_token_ids"]).encode()).hexdigest()
            == r["generated_ids_sha256"]
        )
        yield q, r, answer_key(f"qwen-retention-train-{i}", r["text"]), gold


def native_score():
    from fractions import Fraction

    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    chart = RUN / "ridge-calibration-answers.json"
    assert (
        hashlib.sha256(chart.read_bytes()).hexdigest()
        == read(MISSES)["w8_answers_sha256"]
    )
    blind = blind_readings()
    rows = {}
    for q, r, k, g in native_examples():
        a = blind.get(k) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + k)
        rows[q["id"]] = {
            "correct": a["answer"] is not None and Fraction(a["answer"]) == Fraction(g),
            "gold": g,
            "answer": a["answer"],
            "key": k,
            "eos": r["eos"],
        }
    base = read(chart)
    assert len(rows) == base["n"] - base["correct"]
    save(
        RUN / "ridge-teacher-miss-answers.json",
        {
            "w8_correct": base["correct"],
            "total_train_questions": base["n"],
            "misses": len(rows),
            "teacher_correct_on_misses": sum(r["correct"] for r in rows.values()),
            "rows": rows,
        },
    )


def trajectory_manifest():
    base = read(RUN / "ridge-calibration-answers.json")["rows"]
    native = read(RUN / "ridge-teacher-miss-answers.json")["rows"]
    design = read(DESIGN)
    training = {r["id"]: r for r in data()["train"] if r["source"] == "gsm8k-train"}
    records = []
    for q in design["rollouts"]:
        i = q["id"]
        if base[str(i)]["correct"]:
            label, folder = "preserve-w8", ROLLOUT
        elif native[str(i)]["correct"]:
            label, folder = "correct-with-native", TEACHER
        else:
            ids = training[i]["ids"]
            assert ids[: len(q["ids"])] == q["ids"]
            suffix = ids[len(q["ids"]) :]
            records.append(
                {
                    "id": i,
                    "kind": "human-reference",
                    "source": "results/writer-placement/data.json",
                    "list": "train",
                    "source_name": "gsm8k-train",
                    "prefix_length": len(q["ids"]),
                    "answer_tokens": len(suffix),
                    "answer_ids_sha256": hashlib.sha256(
                        str(suffix).encode()
                    ).hexdigest(),
                }
            )
            continue
        path = folder / f"{i}.json"
        r = read(path)
        assert r["id"] == i and r["site"] == q["site"]
        tokens = r["span_token_ids"]
        sha = hashlib.sha256(str(tokens).encode()).hexdigest()
        assert sha == r["generated_ids_sha256"]
        records.append(
            {
                "id": i,
                "kind": label,
                "source": str(path),
                "token_field": "span_token_ids",
                "eos": r["eos"],
                "answer_tokens": len(tokens),
                "answer_ids_sha256": sha,
            }
        )
    assert len({r["id"] for r in records}) == 384
    save(
        RUN / "ridge-task-trajectories.json",
        {
            "train_sha256": design["train_sha256"],
            "counts": {
                kind: sum(r["kind"] == kind for r in records)
                for kind in ("preserve-w8", "correct-with-native", "human-reference")
            },
            "selection": "Existing original training questions only. Retain W8-generated text on final numeric success; use actual native greedy answer when W8 failed and W0 succeeded. Store the existing human reference for questions where both missed. Generated traces may be truncated; record EOS exactly. Labels certify numeric outcomes only.",
            "rows": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=(
            "prepare",
            "review",
            "score",
            "select-misses",
            "review-misses",
            "score-misses",
            "manifest",
            "local",
            "diamond",
            "x570",
        ),
    )
    p.add_argument("--native-misses", action="store_true")
    args = p.parse_args()
    action = args.action
    if action == "prepare":
        prepare()
    elif action == "review":
        from writer_kv23_score import review

        review("ridge-calibration", "fitwcal")
    elif action == "score":
        calibration_score()
    elif action == "select-misses":
        select_misses()
    elif action == "review-misses":
        from writer_kv23_score import review

        review("ridge-teacher-misses", "fitwsrc")
    elif action == "score-misses":
        native_score()
    elif action == "manifest":
        trajectory_manifest()
    elif args.native_misses:
        native_misses(action)
    else:
        worker(action)
