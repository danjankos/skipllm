"""Find original training questions where the deployed warm Writer and native model disagree."""

import argparse
import fcntl
import hashlib
from collections import Counter
from fractions import Fraction
from pathlib import Path

from answer_recovery import answer_key
from writer_followup import generate, read, save
from writer_fork_study import DESIGN, OLD, ROOT, W8
from writer_fork_transfer import TRAIN
from writer_placement import load
from writer_ridge_data import DESIGN as CALIBRATION
from writer_ridge_data import TEACHER
from writer_task_divergence import FOLDER as NATIVE
from writer_task_policy import install, sha

FOLDER = ROOT / "warm-calibration"


def worker(site):
    model, tok = load()
    digest = install(model, "uniform")
    assert digest == read(DESIGN)["warm_sha256"]
    used = {q["id"] for q in read(TRAIN)["panel"]}
    FOLDER.mkdir(parents=True, exist_ok=True)
    for q in read(CALIBRATION)["rollouts"]:
        if q["id"] in used or q["site"] != site:
            continue
        f = FOLDER / f"{q['id']}.json"
        if f.exists():
            continue
        with f.with_suffix(".claim").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not f.exists():
                v = generate(
                    model, tok, q, "W8", max_new_tokens=2048, record_span=(0, 2048)
                )
                save(
                    f,
                    {**v, "arm": "uniform", "site": site, "checkpoint_sha256": digest},
                )


def samples(partial):
    from depth_study import read_rows

    used = {q["id"] for q in read(TRAIN)["panel"]}
    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    digest = read(DESIGN)["warm_sha256"]
    for q in read(CALIBRATION)["rollouts"]:
        f = (
            ROOT / "training/free/uniform" if q["id"] in used else FOLDER
        ) / f"{q['id']}.json"
        if partial and not f.exists():
            continue
        v = read(f)
        assert (v["id"], v["site"], v["arm"], v["depth"], v["checkpoint_sha256"]) == (
            q["id"],
            q["site"],
            "uniform",
            24,
            digest,
        )
        assert tuple(v["sources"]) == W8 and (v["eos"] or v["steps"] == 2048)
        assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]] in v[
            "gpu"
        ]
        assert (
            len(v["span_token_ids"]) == v["steps"] - int(v["eos"])
            and hashlib.sha256(str(v["span_token_ids"]).encode()).hexdigest()
            == v["generated_ids_sha256"]
        )
        yield (
            {**q, "question": source[q["id"]]["question"]},
            v,
            answer_key(f"qwen-retention-train-{q['id']}", v["text"]),
        )


def report():
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    blind = blind_readings()
    old = read(OLD / "training-divergence.json")["rows"]
    used = {q["id"]: q for q in read(TRAIN)["panel"]}
    cases = []
    rows = {}
    counts = Counter()
    for q, r, k in samples(False):
        i = q["id"]
        original = old[str(i)]
        a = blind.get(k) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + k)
        correct = a["answer"] is not None and Fraction(a["answer"]) == Fraction(
            original["gold"]
        )
        w0, w8 = original["w0_correct"], original["w8_correct"]
        counts[f"W0={w0},W8={w8},uniform={correct}"] += 1
        rows[i] = {
            "warm_correct": correct,
            "w0_correct": w0,
            "w8_correct": w8,
            "warm_answer": a["answer"],
            "key": k,
            "eos": r["eos"],
            "generated_ids_sha256": r["generated_ids_sha256"],
        }
        if correct == w0:
            continue
        nat = read((NATIVE if w8 else TEACHER) / f"{i}.json")
        assert nat["generated_ids_sha256"] == original["w0_sha256"]
        x, y = r["span_token_ids"], nat["span_token_ids"]
        d = next(
            (j for j, (t, u) in enumerate(zip(x, y)) if t != u), min(len(x), len(y))
        )
        seen = used.get(i)
        repeated = bool(
            seen
            and d < len(x)
            and d < len(y)
            and seen["shared"] == x[:d]
            and seen["w8_next"] == x[d]
            and seen["native_tokens"][0] == y[d]
        )
        cases.append(
            {
                **q,
                "group": "preserve" if correct else "recover",
                "at": d,
                "shared": x[:d],
                "warm_next": x[d] if d < len(x) else None,
                "native_next": y[d] if d < len(y) else None,
                "in_old_40": seen is not None,
                "identical_old_fork": repeated,
                "warm_sha256": r["generated_ids_sha256"],
                "w0_sha256": nat["generated_ids_sha256"],
            }
        )
    assert len(rows) == 384
    save(
        ROOT / "warm-training-errors.json",
        {
            "warm_checkpoint_sha256": read(DESIGN)["warm_sha256"],
            "native_archive_sha256": sha(OLD / "training-divergence.json"),
            "n": len(rows),
            "correct": sum(x["warm_correct"] for x in rows.values()),
            "strata": dict(counts),
            "cases": cases,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("local", "diamond", "x570", "report"))
    a = p.parse_args().action
    if a == "report":
        report()
    else:
        worker(a)
