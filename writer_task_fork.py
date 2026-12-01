"""On paired training disagreements, force the first one or eight native tokens, then let W8 finish."""

import argparse
import fcntl

import torch

from writer_followup import greedy_decode, read, route, save
from writer_kv23 import W8
from writer_placement import load
from writer_ridge_data import DESIGN as CALIBRATION
from writer_ridge_data import ROLLOUT, TEACHER
from writer_task_divergence import FOLDER
from writer_task_policy import ROOT, sha
from writer_trial import conditional

PLAN = ROOT / "fork-design.json"
ARMS = ("native-one", "native-eight")


def prepare():
    scores = ROOT / "training-divergence.json"
    previous = read(scores)["rows"]
    panel = []
    for q in read(CALIBRATION)["rollouts"]:
        i = q["id"]
        row = previous[str(i)]
        if row["w8_correct"] == row["w0_correct"]:
            continue
        base = read(ROLLOUT / f"{i}.json")
        nat = read((FOLDER if row["w8_correct"] else TEACHER) / f"{i}.json")
        x, y = base["span_token_ids"], nat["span_token_ids"]
        d = row["first_difference"]
        assert d is not None and x[:d] == y[:d] and x[d : d + 1] != y[d : d + 1]
        assert (
            base["generated_ids_sha256"] == row["w8_sha256"]
            and nat["generated_ids_sha256"] == row["w0_sha256"]
        )
        panel.append(
            {
                **q,
                "group": "preserve" if row["w8_correct"] else "recover",
                "at": d,
                "shared": x[:d],
                "w8_next": x[d] if d < len(x) else None,
                "native_tokens": y[d : d + 8],
                "native_ended": nat["eos"] and len(y) - d < 8,
            }
        )
    save(
        PLAN,
        {
            "parent_sha256": sha(scores),
            "panel": panel,
            "protocol": "Every original training question with opposite W8/W0 final correctness. Run deployed W8 alone, check every spontaneous common-prefix token and W8 greedy choice at the first divergence against its archive. At that point force the native continuation for up to one or eight token steps (respect native EOS), then W8 generates freely to the same global 2048 cap. No cache replacement. This is a diagnostic using known native tokens on training questions.",
        },
    )


@torch.inference_mode()
def intervene(model, tok, row, arm, *, measure_margin=False):
    n = 1 if arm == "native-one" else 8
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops]) | {tok.eos_token_id}
    forced = row["native_tokens"][:n]
    end = len(forced) < n and row["native_ended"]
    index = 0
    changes = 0
    clamped = 0
    verified = False
    margin = None

    def step(ids, cache):
        nonlocal index, changes, clamped, verified, margin
        out = conditional(model, ids, cache)
        greedy = int(out.logits[0, -1].argmax())
        if index < row["at"]:
            assert greedy == row["shared"][index]
        pos = index - row["at"]
        if pos == 0:
            expected = row["w8_next"]
            assert (greedy in stops) if expected is None else greedy == expected
            verified = True
            if measure_margin:
                logits = out.logits[0, -1]
                margin = float(logits[greedy]) - float(logits[forced[0]])
        target = None
        if 0 <= pos < len(forced):
            target = forced[pos]
        elif pos == len(forced) and end:
            target = tok.eos_token_id
        if target is not None:
            clamped += 1
            changes += int(target != greedy)
            out.logits[0, -1].fill_(float("-inf"))
            out.logits[0, -1, target] = 0
        index += 1
        return out

    with route(model, W8, 24):
        r = greedy_decode(model, tok, row, step, max_new_tokens=2048)
    assert verified and changes >= 1 and clamped == len(forced) + int(end)
    return {
        **r,
        **({"student_margin": margin} if measure_margin else {}),
        "site": row["site"],
        "arm": arm,
        "depth": 24,
        "checked_common_prefix": row["at"],
        "forced_steps": clamped,
        "changed_greedy_steps": changes,
    }


def worker(site):
    model, tok = load()
    for q in read(PLAN)["panel"]:
        if q["site"] != site:
            continue
        for a in ARMS:
            f = ROOT / "fork" / a / f"{q['id']}.json"
            if f.exists():
                continue
            f.parent.mkdir(exist_ok=True, parents=True)
            with f.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not f.exists():
                    save(f, intervene(model, tok, q, a))


def samples(partial):
    from pathlib import Path

    from answer_recovery import answer_key
    from depth_study import read_rows

    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    for q in read(PLAN)["panel"]:
        for arm in ARMS:
            f = ROOT / "fork" / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["arm"],
                r["site"],
                r["id"],
                r["depth"],
                r["checked_common_prefix"],
            ) == (arm, q["site"], q["id"], 24, q["at"])
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"] and (r["eos"] or r["steps"] == 2048)
            yield (
                {**q, "question": source[q["id"]]["question"]},
                r,
                answer_key(f"qwen-retention-train-{q['id']}", r["text"]),
            )


def score():
    from fractions import Fraction

    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    ref = read(ROOT / "training-divergence.json")["rows"]
    assert sha(ROOT / "training-divergence.json") == read(PLAN)["parent_sha256"]
    answers = {a: {} for a in ARMS}
    blind = blind_readings()
    for q, r, key in samples(False):
        a = blind.get(key) or extract(r)
        if a is None:
            raise ValueError("Missing blind reading " + key)
        g = ref[str(q["id"])]["gold"]
        answers[r["arm"]][q["id"]] = {
            "gold": g,
            "answer": a["answer"],
            "correct": a["answer"] is not None and Fraction(a["answer"]) == Fraction(g),
            "eos": r["eos"],
            "key": key,
            "changed_argmax": r["changed_greedy_steps"],
            "forced_steps": r["forced_steps"],
            "emitted_sha256": r["generated_ids_sha256"],
        }
    groups = {}
    for cat in ("recover", "preserve"):
        ids = [q["id"] for q in read(PLAN)["panel"] if q["group"] == cat]
        natural_followthrough = 0
        for i in ids:
            a, b = (answers[name][i] for name in ARMS)
            assert a["changed_argmax"] == 1
            same = a["emitted_sha256"] == b["emitted_sha256"]
            assert same == (b["changed_argmax"] == 1)
            natural_followthrough += int(same)
        groups[cat] = {
            "identical_one_vs_eight_generations": natural_followthrough,
            "n": len(ids),
            "correct": {
                a: sum(records[i]["correct"] for i in ids)
                for a, records in answers.items()
            },
            "eight_vs_one": math_pair(
                answers["native-eight"], answers["native-one"], ids
            ),
            "both_correct": sum(
                answers["native-one"][i]["correct"]
                and answers["native-eight"][i]["correct"]
                for i in ids
            ),
        }
    save(ROOT / "fork-scores.json", {"groups": groups, "rows": answers})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("prepare", "score", "local", "diamond", "x570")
    )
    a = parser.parse_args().action
    if a == "prepare":
        prepare()
    elif a == "score":
        score()
    else:
        worker(a)
