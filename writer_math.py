"""Paired free-response math and blinded numeric reading for writer placement."""

import argparse
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

from answer_recovery import answer_key, automatic, checked_reading, jsonlines

RUN = Path("results/writer-placement")
SHARDS = 6
SELECTION = RUN / os.environ.get("WRITER_MATH_SELECTION", "selection.json")
CANDIDATES = [
    "W0",
    "W1",
    "W2",
    "W3",
    "W4",
    "W5",
    "W6",
    "kl",
    "read",
    "kv-hidden",
    "aligned",
]


def read(path):
    return json.loads(path.read_text())


def layouts():
    masks = {
        name: tuple(src) for name, src in read(RUN / "study.json")["fixed"].items()
    }
    if SELECTION.exists():
        masks["W6"] = tuple(read(SELECTION)["sources"])
    return masks


def alias(name):
    if name == "W6":
        src = layouts()
        return next(k for k, v in src.items() if v == src[name])
    return name


def part(arm, k):
    return RUN / "math" / f"{arm}.{k}.json"


def generate(arm, k, *, replay=False):
    import torch

    from experiment import write_json
    from writer_alignment import load_arm
    from writer_placement import context, data, load
    from writer_trial import conditional

    m, tok = load()
    questions = data()["math"][k::SHARDS]
    target = part(arm, k)
    if replay:
        plan = read(RUN / "math-replay-plan.json")
        if (
            arm not in plan["arms"]
            or plan["device"] not in torch.cuda.get_device_name()
        ):
            raise ValueError("Cross-device replay does not match registration")
        by_id = {q["id"]: q for q in data()["math"]}
        questions = [by_id[i] for i in plan["ids"][k :: plan["shards"]]]
        target = RUN / "math-replay" / f"{arm}.{k}.json"
    masks = layouts()
    if arm in masks:
        s = masks[arm]
    else:
        w = load_arm(m, arm)
        w.install()
        del w
        s = (16, 20)
    eos = m.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    out = []
    with torch.inference_mode(), context(m, s):
        for r in questions:
            ids = torch.tensor([r["ids"]], device=m.device)
            pred = conditional(m, ids)
            generated = []
            for step in range(1024):
                token = pred.logits[:, -1].argmax(-1, keepdim=True)
                n = token.item()
                if n in stops:
                    break
                generated.append(n)
                pred = conditional(m, token, pred.past_key_values)
            out.append(
                {
                    "id": r["id"],
                    "text": tok.decode(generated, skip_special_tokens=True),
                    "steps": step + 1,
                    "eos": n in stops,
                }
            )
    write_json(
        target,
        {
            "arm": arm,
            "entries": s,
            "depth": 24,
            "limit": 1024,
            "gpu": torch.cuda.get_device_name(),
            "rows": out,
        },
    )


def worker(site):
    devices = read(RUN / "math-device-plan.json")["shard_devices"]
    folder = RUN / "math"
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        pending = False
        for arm in CANDIDATES:
            if arm == "W6" and not SELECTION.exists():
                pending = True
                continue
            if alias(arm) != arm:
                continue
            for k, device in enumerate(devices):
                if site != device:
                    continue
                dest = part(arm, k)
                if dest.exists():
                    continue
                pending = True
                if (
                    not arm.startswith("W")
                    and not (RUN / arm / "training.json").exists()
                ):
                    continue
                lock = dest.with_suffix(".lock")
                try:
                    lock.mkdir()
                except FileExistsError:
                    continue
                try:
                    if dest.exists():
                        continue
                    with dest.with_suffix(".log").open("w") as f:
                        subprocess.run(
                            [
                                sys.executable,
                                "writer_math.py",
                                "generate",
                                "--arm",
                                arm,
                                "--shard",
                                str(k),
                            ],
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                finally:
                    lock.rmdir()
                break
            else:
                continue
            break
        else:
            if not pending:
                return
            time.sleep(5)


def responses(partial):
    d = read(RUN / "data.json")["math"]
    devices = read(RUN / "math-device-plan.json")
    masks = layouts()
    for a in CANDIDATES:
        if a == "W6" and not SELECTION.exists() and partial:
            continue
        for k in range(SHARDS):
            f = part(alias(a), k)
            if partial and not f.exists():
                continue
            doc = read(f)
            assert devices["shard_devices"][k] in doc["gpu"]
            assert [q["id"] for q in d[k::SHARDS]] == devices["ids_by_shard"][k]
            assert tuple(doc["entries"]) == masks.get(a, (16, 20))
            assert (
                doc["arm"] == alias(a) and doc["depth"] == 24 and doc["limit"] == 1024
            )
            for r, q in zip(doc["rows"], d[k::SHARDS], strict=True):
                assert r["id"] == q["id"]
                yield a, q, r, answer_key("qwen-gsm8k-" + str(q["id"]), r["text"])


def review(batch):
    folder = RUN / "review"
    folder.mkdir(exist_ok=True)
    assigned = {r["id"] for f in folder.glob("*-input.jsonl") for r in jsonlines(f)}
    waiting = {}
    for _, q, r, key in responses(True):
        if key not in assigned and automatic(r["text"]) is None:
            waiting[key] = {"id": key, "question": q["question"], "output": r["text"]}
    for i, who in enumerate(("luna", "math", "text")):
        with (folder / f"{batch}-{who}-input.jsonl").open("x") as f:
            for k in sorted(waiting)[i::3]:
                print(json.dumps(waiting[k], ensure_ascii=False), file=f)
    print(len(waiting))


def score():
    from scipy.stats import binomtest

    from experiment import write_json

    blind = {}
    for file in (RUN / "review").glob("*-output.jsonl"):
        assigned = {
            r["id"]
            for r in jsonlines(file.with_name(file.name.replace("-output", "-input")))
        }
        for r in jsonlines(file):
            assert r["id"] in assigned
            blind[r["id"]] = r
    adjudications = RUN / "reading-adjudications.jsonl"
    if adjudications.exists():
        for r in jsonlines(adjudications):
            blind[r["id"]] = r
    vals = {}
    reads = {}
    out = {}
    for a, q, r, k in responses(False):
        v = blind.get(k) or automatic(r["text"])
        if v is None:
            raise ValueError("Missing blind reading " + k)
        rd = checked_reading({"id": k, **v}, r["text"])
        reads[k] = {"id": k, **rd}
        v = Fraction(rd["answer"]) if rd["answer"] is not None else None
        vals[a, q["id"]] = v
        gold = Fraction(q["gold"])
        agrees = v is not None and v == vals["W0", q["id"]]
        out.setdefault(a, []).append(
            {
                "id": q["id"],
                "answer": str(v) if v is not None else None,
                "gold": str(gold),
                "correct": v == gold,
                "native_agreement": agrees,
                "response_id": k,
            }
        )
    with (RUN / "blind-math.jsonl").open("w") as f:
        for k in sorted(reads):
            print(json.dumps(reads[k], ensure_ascii=False), file=f)
    summary = {
        a: {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "native_agreement": sum(r["native_agreement"] for r in rows),
        }
        for a, rows in out.items()
    }
    pairs = {}
    for a, b in [
        ("W2", "W1"),
        ("W3", "W2"),
        ("W6", "W2"),
        ("W6", "W4"),
        ("W6", "W5"),
        ("kl", "W2"),
        ("aligned", "kl"),
        ("read", "kl"),
        ("aligned", "kv-hidden"),
    ]:
        left = {r["id"]: r["correct"] for r in out[a]}
        right = {r["id"]: r["correct"] for r in out[b]}
        gain = sum(left[i] and not right[i] for i in left)
        loss = sum(not left[i] and right[i] for i in left)
        pairs[f"{a} vs {b}"] = {
            "gained": gain,
            "lost": loss,
            "paired_p": binomtest(gain, gain + loss).pvalue if gain + loss else 1,
        }
    write_json(
        RUN / "math-results.json", {"summary": summary, "pairs": pairs, "rows": out}
    )


def hardware_replay(prepare):
    from experiment import write_json

    plan = read(RUN / "math-replay-plan.json")
    questions = {r["id"]: r for r in read(RUN / "data.json")["math"]}
    primary = read(RUN / "math-results.json")["rows"]
    folder = RUN / "math-replay"
    frozen = {r["id"]: r for r in jsonlines(RUN / "blind-math.jsonl")}
    for f in folder.glob("*-output.jsonl"):
        assigned = {
            r["id"] for r in jsonlines(f.with_name(f.name.replace("-output", "-input")))
        }
        for r in jsonlines(f):
            assert r["id"] in assigned
            frozen[r["id"]] = r
    waiting, results, answers = {}, {}, {}
    for arm in plan["arms"]:
        old = {r["id"]: r for r in primary[arm]}
        rows = []
        for k in range(plan["shards"]):
            part = read(folder / f"{arm}.{k}.json")
            assert part["arm"] == arm and plan["device"] in part["gpu"]
            assert (
                tuple(part["entries"]) == layouts()[arm]
                and part["depth"] == 24
                and part["limit"] == 1024
            )
            assert [r["id"] for r in part["rows"]] == plan["ids"][k :: plan["shards"]]
            for row in part["rows"]:
                qid = row["id"]
                key = answer_key("qwen-gsm8k-" + str(qid), row["text"])
                v = frozen.get(key) or automatic(row["text"])
                if v is None:
                    waiting[key] = {
                        "id": key,
                        "question": questions[qid]["question"],
                        "output": row["text"],
                    }
                    continue
                v = checked_reading({"id": key, **v}, row["text"])
                answers[key] = {"id": key, **v}
                value = Fraction(v["answer"]) if v["answer"] is not None else None
                rows.append(
                    {
                        "id": qid,
                        "response_id": key,
                        "answer": v["answer"],
                        "original_correct": old[qid]["correct"],
                        "correct": value == Fraction(questions[qid]["gold"]),
                        "eos": row["eos"],
                    }
                )
        results[arm] = rows
    if prepare:
        for i, who in enumerate(("luna", "math", "text")):
            with (folder / (who + "-input.jsonl")).open("x") as f:
                for key in sorted(waiting)[i::3]:
                    print(json.dumps(waiting[key], ensure_ascii=False), file=f)
        return
    if waiting:
        raise ValueError(f"Missing {len(waiting)} blind replay readings")
    summary = {
        a: {
            "n": len(rs),
            "correct_mi250": sum(r["correct"] for r in rs),
            "correct_4090": sum(r["original_correct"] for r in rs),
        }
        for a, rs in results.items()
    }
    write_json(
        RUN / "math-replay-results.json",
        {"summary": summary, "rows": results, "readings": answers},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["generate", "worker", "review", "score"])
    p.add_argument("--arm", choices=CANDIDATES)
    p.add_argument("--shard", type=int)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--site", choices=("4090", "R9700", "MI250"), default="4090")
    p.add_argument("--batch")
    a = p.parse_args()
    if a.action == "generate":
        generate(a.arm, a.shard, replay=a.replay)
    elif a.action == "worker":
        worker(a.site)
    elif a.action in ("review", "score") and a.replay:
        hardware_replay(a.action == "review")
    elif a.action == "review":
        review(a.batch)
    else:
        score()
