"""Measure spontaneous and fixed-prefix decisions on training and out-of-sample disagreements."""

import argparse
import fcntl
from fractions import Fraction
from statistics import mean, median

import torch

from answer_recovery import answer_key
from writer_followup import generate, read, save
from writer_fork_margin import probe
from writer_fork_study import ARMS, DESIGN, LEARNED, OLD, ROOT
from writer_placement import load
from writer_task_policy import freeze, install, sha

TRAIN = OLD / "fork-design.json"
NEW = ROOT / "new-forks.json"
STUDENT = ("uniform", *LEARNED)


def new_forks():
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    qs = read(DESIGN)["panels"]["new"]
    if not all(
        (ROOT / "new" / arm / f"{q['id']}.json").exists()
        for q in qs
        for arm in ("W0", "W8")
    ):
        return False
    blind = blind_readings()
    gold = read(ROOT / "new-gold.json")
    panel, terminal = [], []
    for q in qs:
        key = str(q["id"])
        rows = [read(ROOT / "new" / a / (key + ".json")) for a in ("W0", "W8")]
        ans = [
            blind.get(answer_key("qwen-retention-train-" + key, r["text"]))
            or extract(r)
            for r in rows
        ]
        if any(v is None for v in ans):
            return False
        correct = [
            v["answer"] is not None and Fraction(v["answer"]) == Fraction(gold[key])
            for v in ans
        ]
        if correct[0] == correct[1]:
            continue
        y, x = (r["span_token_ids"] for r in rows)
        d = next(
            (j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
        )
        if d == min(len(x), len(y)):
            terminal.append(q["id"])
            continue
        panel.append(
            {
                **q,
                "group": "preserve" if correct[1] else "recover",
                "at": d,
                "shared": x[:d],
                "w8_next": x[d],
                "native_tokens": [y[d]],
                "w0_sha256": rows[0]["generated_ids_sha256"],
                "w8_sha256": rows[1]["generated_ids_sha256"],
            }
        )
    freeze(
        NEW,
        {
            "design_sha256": sha(DESIGN),
            "panel": panel,
            "terminal_ids": terminal,
            "n_total": len(qs),
        },
    )
    return True


@torch.inference_mode()
def worker(site, panel):
    model, tok = load()
    qs = read(TRAIN if panel == "training" else NEW)["panel"]
    for arm in STUDENT if panel == "training" else ARMS:
        digest = (
            install(model, arm, ROOT)
            if arm in LEARNED
            else install(model, arm)
            if arm == "uniform"
            else None
        )
        for q in qs:
            if q["site"] != site:
                continue
            kinds = (
                (("margin", "free") if arm in LEARNED else ("free",))
                if panel == "training"
                else ("margin",)
            )
            for kind in kinds:
                f = ROOT / panel / kind / arm / f"{q['id']}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                if f.exists():
                    continue
                with f.with_suffix(".claim").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if f.exists():
                        continue
                    if kind == "margin":
                        r = probe(model, arm, q, site, digest)
                    else:
                        r = generate(
                            model,
                            tok,
                            q,
                            "W8",
                            max_new_tokens=2048,
                            record_span=(0, 2048),
                        )
                        r.update(arm=arm, site=site, checkpoint_sha256=digest)
                    save(f, r)


def train_samples(partial=False):
    import hashlib
    from pathlib import Path

    from depth_study import read_rows

    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    digests = {
        a: read((ROOT if a in LEARNED else OLD) / (a + "-train.json"))[
            "checkpoint_sha256"
        ]
        for a in STUDENT
    }
    for q in read(TRAIN)["panel"]:
        for arm in STUDENT:
            f = ROOT / "training/free" / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["arm"],
                r["site"],
                r["id"],
                r["depth"],
                r["checkpoint_sha256"],
            ) == (arm, q["site"], q["id"], 24, digests[arm])
            assert (r["eos"] or r["steps"] == 2048) and len(r["span_token_ids"]) == r[
                "steps"
            ] - int(r["eos"])
            assert (
                hashlib.sha256(str(r["span_token_ids"]).encode()).hexdigest()
                == r["generated_ids_sha256"]
            )
            yield (
                {**q, "question": source[q["id"]]["question"]},
                r,
                answer_key(f"qwen-retention-train-{q['id']}", r["text"]),
            )


def summarize():
    from writer_followup_score import extract
    from writer_kv23_score import blind_readings

    blind = blind_readings()
    div = read(OLD / "training-divergence.json")["rows"]
    calc = {}
    for q, r, key in train_samples():
        a = blind.get(key) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + key)
        correct = a["answer"] is not None and Fraction(a["answer"]) == Fraction(
            div[str(q["id"])]["gold"]
        )
        calc[(q["id"], r["arm"])] = {
            "answer": a["answer"],
            "correct": correct,
            "key": key,
        }
    fresh = read(ROOT / "new-scores.json")["rows"]
    old = read(OLD / "fork-margin-scores.json")["rows"]
    study = {}
    for panel, plan in (("training", TRAIN), ("transfer", NEW)):
        qs = read(plan)["panel"]
        data = {a: {} for a in ARMS}
        for q in qs:
            i = q["id"]
            for a in ARMS:
                train = panel == "training"
                prior = train and a not in LEARNED
                v = (
                    old[a][str(i)]
                    if prior
                    else read(ROOT / panel / "margin" / a / f"{i}.json")
                )
                digest = (
                    read((ROOT if a in LEARNED else OLD) / (a + "-train.json"))[
                        "checkpoint_sha256"
                    ]
                    if a in STUDENT
                    else None
                )
                assert (
                    v["arm"],
                    v["id"],
                    v["site"],
                    v["group"],
                    v["checkpoint_sha256"],
                ) == (a, i, q["site"], q["group"], digest)
                assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                    q["site"]
                ] in v["gpu"]
                win = v["global_top1"] == v["winner_token"]
                arrived = v["prefix_argmax_mismatches"] == 0
                if train and a in ("W0", "W8"):
                    correct = div[str(i)][a.lower() + "_correct"]
                    assert arrived and win == correct
                else:
                    raw = read(
                        (ROOT / "training/free" if train else ROOT / "new")
                        / a
                        / f"{i}.json"
                    )
                    tokens = raw["span_token_ids"]
                    d = len(q["shared"])
                    # A decoded EOS at the fork still counts as arrival at the prefix.
                    assert arrived == (len(tokens) >= d and tokens[:d] == q["shared"])
                    assert (arrived and win) == (
                        len(tokens) > d
                        and tokens[:d] == q["shared"]
                        and tokens[d] == v["winner_token"]
                    )
                    correct = (
                        calc[i, a]["correct"] if train else fresh[a][str(i)]["correct"]
                    )
                data[a][i] = {
                    **v,
                    "correct": correct,
                    "arrived": arrived,
                    "winner": win,
                }
        groups = {}
        for t in ("all", "recover", "preserve"):
            ids = [q["id"] for q in qs if t == "all" or q["group"] == t]
            group = {}
            for a in ARMS:
                rr = [data[a][i] for i in ids]
                group[a] = {
                    "n": len(rr),
                    "correct": sum(r["correct"] for r in rr),
                    "top1_winner": sum(r["winner"] for r in rr),
                    "arrived": sum(r["arrived"] for r in rr),
                    "arrived_and_winner": sum(r["arrived"] and r["winner"] for r in rr),
                    "correct_after_arrived_winner": sum(
                        r["correct"] and r["arrived"] and r["winner"] for r in rr
                    ),
                    "mean_margin": mean(r["winner_minus_loser"] for r in rr),
                    "median_margin": median(r["winner_minus_loser"] for r in rr),
                }
            groups[t] = group
        study[panel] = {"groups": groups, "rows": data}
    save(ROOT / "mechanism.json", study)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("prepare", "summarize", "local", "diamond", "x570")
    )
    p.add_argument("panel", nargs="?", choices=("training", "transfer"))
    a = p.parse_args()
    if a.action == "prepare":
        print(new_forks())
    elif a.action == "summarize":
        summarize()
    else:
        worker(a.action, a.panel)
