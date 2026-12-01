"""Compare the two observed tokens with the same continuation model, cache semantics and history."""

import argparse
import fcntl
from fractions import Fraction
from pathlib import Path

import torch

from answer_recovery import answer_key
from writer_followup import greedy_decode, read, route, save
from writer_fork_study import DESIGN, ROOT, W8
from writer_fork_transfer import NEW, OLD, TRAIN
from writer_placement import load
from writer_task_policy import install, sha
from writer_trial import conditional

BRANCHES = ("winner", "loser")


def panel_path(panel):
    return TRAIN if panel == "training" else NEW


@torch.inference_mode()
def worker(site, panel):
    model, tok = load()
    digest = install(model, "uniform")
    assert digest == read(DESIGN)["warm_sha256"]
    for q in read(panel_path(panel))["panel"]:
        if q["site"] != site:
            continue
        i = q["id"]
        w0, w8 = q["native_tokens"][0], q["w8_next"]
        candidates = (w0, w8) if q["group"] == "recover" else (w8, w0)
        raw = read(
            (ROOT / "training/free" if panel == "training" else ROOT / "new")
            / "uniform"
            / f"{i}.json"
        )
        assert raw["checkpoint_sha256"] == digest and raw["site"] == site
        for name, token in zip(BRANCHES, candidates, strict=True):
            f = ROOT / "counterfactual" / panel / name / f"{i}.json"
            f.parent.mkdir(exist_ok=True, parents=True)
            if f.exists():
                continue
            with f.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if f.exists():
                    continue
                prefix = q["shared"] + [token]
                reuse = raw["span_token_ids"][: len(prefix)] == prefix
                if reuse:
                    r = {
                        k: raw[k]
                        for k in (
                            "id",
                            "gpu",
                            "text",
                            "steps",
                            "eos",
                            "generated_ids_sha256",
                        )
                    }
                    r["prefix_argmax_disagreements"] = 0
                else:
                    with route(model, W8, 24):
                        r = greedy_decode(
                            model,
                            tok,
                            q,
                            lambda ids, cache: conditional(model, ids, cache),
                            max_new_tokens=2048,
                            forced_prefix=prefix,
                            record_span=(0, len(prefix)),
                        )
                    assert (
                        r.pop("span_token_ids") == prefix
                        and r["prefix_argmax_disagreements"] > 0
                    )
                save(
                    f,
                    {
                        **r,
                        "arm": name,
                        "site": site,
                        "checkpoint_sha256": digest,
                        "depth": 24,
                        "prefix_length": len(q["shared"]),
                        "token": token,
                        "reused_spontaneous": reuse,
                    },
                )


def samples(panel, partial):
    from depth_study import read_rows

    source = (
        read_rows(
            Path(
                read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                    "path"
                ]
            )
        )
        if panel == "training"
        else None
    )
    digest = read(DESIGN)["warm_sha256"]
    for q in read(panel_path(panel))["panel"]:
        for arm in BRANCHES:
            f = ROOT / "counterfactual" / panel / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            expected = (
                q["native_tokens"][0]
                if (q["group"] == "recover") == (arm == "winner")
                else q["w8_next"]
            )
            assert (
                r["id"],
                r["site"],
                r["arm"],
                r["depth"],
                r["token"],
                r["checkpoint_sha256"],
            ) == (q["id"], q["site"], arm, 24, expected, digest)
            assert r["prefix_length"] == q["at"] and (r["eos"] or r["steps"] == 2048)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            yield (
                (
                    {**q, "question": source[q["id"]]["question"]}
                    if source is not None
                    else q
                ),
                r,
                answer_key(f"qwen-retention-train-{q['id']}", r["text"]),
            )


def summarize():
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    blind = blind_readings()
    checked = {}
    for panel in ("training", "transfer"):
        truth = (
            read(ROOT / "new-gold.json")
            if panel == "transfer"
            else {
                k: v["gold"]
                for k, v in read(OLD / "training-divergence.json")["rows"].items()
            }
        )
        rows = {a: {} for a in BRANCHES}
        for q, r, key in samples(panel, False):
            a = blind.get(key) or extract(r)
            if a is None:
                raise ValueError("Missing reading " + key)
            rows[r["arm"]][q["id"]] = {
                **{
                    k: r[k]
                    for k in (
                        "token",
                        "reused_spontaneous",
                        "prefix_argmax_disagreements",
                        "generated_ids_sha256",
                        "eos",
                    )
                },
                "group": q["group"],
                "answer": a["answer"],
                "key": key,
                "correct": a["answer"] is not None
                and Fraction(a["answer"]) == Fraction(truth[str(q["id"])]),
            }
        groups = {}
        for kind in ("all", "recover", "preserve"):
            ids = [
                i
                for i, r in rows["winner"].items()
                if kind == "all" or r["group"] == kind
            ]
            if not ids:
                continue
            x, y = rows["winner"], rows["loser"]
            groups[kind] = {
                **math_pair(x, y, ids),
                "both_correct": sum(x[i]["correct"] and y[i]["correct"] for i in ids),
                "both_wrong": sum(
                    not x[i]["correct"] and not y[i]["correct"] for i in ids
                ),
                "warm_spontaneously_used_one_candidate": sum(
                    x[i]["reused_spontaneous"] or y[i]["reused_spontaneous"]
                    for i in ids
                ),
            }
        checked[panel] = {
            "panel_sha256": sha(panel_path(panel)),
            "groups": groups,
            "rows": rows,
        }
    save(ROOT / "counterfactual-scores.json", checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("site", choices=("local", "diamond", "x570", "summarize"))
    p.add_argument("panel", nargs="?", choices=("training", "transfer"))
    a = p.parse_args()
    if a.site == "summarize":
        summarize()
    else:
        worker(a.site, a.panel)
