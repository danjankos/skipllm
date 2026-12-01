"""Replay exact shared histories on their original hardware and compare the two observed next-token choices."""

import argparse
import fcntl
from statistics import mean, median

import torch

from writer_followup import read, route, save
from writer_kv23 import W8
from writer_placement import load
from writer_task_fork import PLAN
from writer_task_policy import ARMS, LEARNED, ROOT, install
from writer_trial import conditional

FOLDER = ROOT / "fork-margin"


def probe(model, arm, q, site, digest, *, with_nll=False):
    with route(model, () if arm == "W0" else W8, 24):
        out = conditional(model, torch.tensor([q["ids"]], device=model.device))
        misses = 0
        for t in q["shared"]:
            misses += int(out.logits[0, -1].argmax().item() != t)
            out = conditional(
                model,
                torch.tensor([[t]], device=model.device),
                out.past_key_values,
            )
    z = out.logits[0, -1].float()
    x = q["w8_next"]
    y = q["native_tokens"][0]
    win, lose = (x, y) if q["group"] == "preserve" else (y, x)
    top = z.argmax().item()
    if arm in ("W8", "W0"):
        assert misses == 0 and top == (x if arm == "W8" else y)
    return {
        "id": q["id"],
        "arm": arm,
        "site": site,
        "gpu": torch.cuda.get_device_name(),
        "group": q["group"],
        "prefix_argmax_mismatches": misses,
        "prefix_tokens": len(q["shared"]),
        "winner_token": win,
        "loser_token": lose,
        "global_top1": top,
        "winner_logit": float(z[win]),
        "loser_logit": float(z[lose]),
        "winner_minus_loser": float(z[win] - z[lose]),
        **(
            {"winner_nll": float(torch.logsumexp(z, dim=-1) - z[win])}
            if with_nll
            else {}
        ),
        "checkpoint_sha256": digest,
    }


@torch.inference_mode()
def worker(site):
    model, _ = load()
    for arm in ARMS:
        digest = install(model, arm) if arm in LEARNED else None
        for q in read(PLAN)["panel"]:
            if q["site"] != site:
                continue
            f = FOLDER / arm / f"{q['id']}.json"
            if f.exists():
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if f.exists():
                    continue
                save(f, probe(model, arm, q, site, digest))


def summarize():
    panel = read(PLAN)["panel"]
    data = {a: {} for a in ARMS}
    for a in ARMS:
        digest = (
            read(ROOT / (a + "-train.json"))["checkpoint_sha256"]
            if a in LEARNED
            else None
        )
        for q in panel:
            r = read(FOLDER / a / f"{q['id']}.json")
            assert (
                r["id"],
                r["site"],
                r["group"],
                r["arm"],
                r["checkpoint_sha256"],
            ) == (q["id"], q["site"], q["group"], a, digest)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            data[a][q["id"]] = r
    group = {}
    for kind in ("preserve", "recover"):
        ids = [q["id"] for q in panel if q["group"] == kind]
        stats = {}
        for a in ARMS:
            rr = [data[a][i] for i in ids]
            stats[a] = {
                "top1_winner": sum(r["global_top1"] == r["winner_token"] for r in rr),
                "top1_other": sum(
                    r["global_top1"] not in (r["winner_token"], r["loser_token"])
                    for r in rr
                ),
                "positive_margin": sum(r["winner_minus_loser"] > 0 for r in rr),
                "ties": sum(r["winner_minus_loser"] == 0 for r in rr),
                "prefix_spontaneously_matches": sum(
                    r["prefix_argmax_mismatches"] == 0 for r in rr
                ),
                "prefix_and_winner_spontaneous": sum(
                    r["prefix_argmax_mismatches"] == 0
                    and r["global_top1"] == r["winner_token"]
                    for r in rr
                ),
                "mean_margin": mean(r["winner_minus_loser"] for r in rr),
                "median_margin": median(r["winner_minus_loser"] for r in rr),
            }
        group[kind] = {"n": len(ids), "arms": stats}
    # Pair preferences are keyed by one real common-prefix context. A single-token intervention
    # distinguishes examples on which switching to the losing/winning native branch affected W8.
    fork = read(ROOT / "fork-scores.json")["rows"]["native-one"]
    supervision = []
    for q in panel:
        key = q["id"]
        w = data["W8"][key]
        baseline_correct = q["group"] == "preserve"
        supervision.append(
            {
                "id": key,
                "input_ids": q["ids"] + q["shared"],
                "winner_token": w["winner_token"],
                "loser_token": w["loser_token"],
                "winning_model": "W8" if baseline_correct else "W0",
                "w8_outcome_changed_by_one_native_token": bool(
                    fork[str(key)]["correct"]
                )
                != baseline_correct,
            }
        )
    save(ROOT / "fork-margin-scores.json", {"groups": group, "rows": data})
    save(
        ROOT / "fork-pair-targets.json",
        {
            "records": supervision,
            "scope": "40 original training questions with opposite final outcomes; win/loss denotes the full original continuation. The one-token intervention flag records whether just the native token changed W8 final correctness. No held-out questions.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("local", "diamond", "x570", "summarize"))
    a = p.parse_args().action
    if a == "summarize":
        summarize()
    else:
        worker(a)
