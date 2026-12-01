"""Matched W8 continuation on verified fork questions, with fixed targets and held-out generation."""

import argparse
import fcntl
import random

import torch

from writer_followup import generate, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import load
from writer_task_policy import DESIGN as OLD_DESIGN
from writer_task_policy import ROOT as OLD
from writer_task_policy import freeze, fresh_panel, install, sha

ROOT = RUN / "fork-position"
DESIGN = ROOT / "design.json"
PLAN = ROOT / "train-plan.json"
LEARNED = ("at-fork", "anywhere", "near-matched")
ARMS = ("W0", "W8", "uniform", *LEARNED)
PANELS = ("new", "prior")


def prepare():
    train = read(OLD / "train.json")
    prior = read(OLD_DESIGN)["panels"]
    ids = {r["id"] for r in train if r["kind"] != "c4"}
    new, gold = fresh_panel(ids, [prior["fresh"], prior["previous"]], 384, 27112851)
    freeze(ROOT / "new-gold.json", gold)
    warm = sha(OLD / "uniform.safetensors")
    assert warm == read(OLD / "uniform-train.json")["checkpoint_sha256"]
    freeze(
        DESIGN,
        {
            "arms": list(ARMS),
            "panels": {"new": new, "prior": prior["fresh"]},
            "seed": 27112851,
            "warm_sha256": warm,
            "archive_train_sha256": sha(OLD / "train.json"),
            "pairs_sha256": sha(OLD / "fork-pair-targets.json"),
            "peak_lr": 1.5e-5,
            "epochs": 4,
            "position_seed": 27112852,
            "schedule_seed": 27112853,
            "local_radius": 32,
            "kl_positions": 32,
            "primary": "Paired numeric final answers on 384 new questions: at-fork vs anywhere and at-fork vs near-matched, two-estimand simultaneous 95% intervals. Report warm uniform, W8 and W0, native-only and W8-only retention, matched 512 prior results separately. No parameter or checkpoint selection on these panels.",
            "training": "Three identical copies of uniform Writer. Only the single hard-token CE position differs for each of 40 original training disagreements. Target is the actual token on the trajectory that answered correctly. Each arm repeats its fixed position four times: observed first fork, one uniformly sampled non-fork answer position, or the non-fork position within 32 tokens whose baseline token NLL best matches the fork. Match by NLL, then distance, then index. Equal 32 uniform warm-teacher KL targets on every sequence, 40 other math + 40 C4 KL-only sequences per epoch sampled without replacement. Full sequences and all epochs held in common; 480 steps total, final checkpoint. No outcome-change filtering, no new cache, no inference routing.",
            "mechanism": "Replay first W0/W8 divergence on all 40 training cases and prospectively on all new W0/W8 math-disagreement cases with two observable divergent tokens. Assess global top1, signed margins and spontaneous arrival at the common prefix.",
        },
    )


@torch.inference_mode()
def select():
    spec = read(DESIGN)
    model, _ = load()
    assert install(model, "uniform") == spec["warm_sha256"]
    rows = read(OLD / "train.json")
    pairs = {q["id"]: q for q in read(OLD / "fork-pair-targets.json")["records"]}
    choices = {}
    rng = random.Random(spec["position_seed"])
    eligible = []
    other_math = []
    other_text = []
    for i, r in enumerate(rows):
        if r["kind"] == "c4":
            other_text.append(i)
            continue
        if r["id"] not in pairs:
            other_math.append(i)
            continue
        eligible.append(i)
        q = pairs[r["id"]]
        ids = r["ids"]
        at = len(q["input_ids"]) - 1
        start = r["positions"][0]
        last = len(ids) - 2
        assert (
            ids[: at + 1] == q["input_ids"]
            and ids[at + 1] == q["winner_token"]
            and start <= at <= last
        )
        nearby = [
            j
            for j in range(
                max(start, at - spec["local_radius"]),
                min(last, at + spec["local_radius"]) + 1,
            )
            if j != at
        ]
        uniform = rng.choice([j for j in range(start, last + 1) if j != at])
        ix = sorted({*nearby, at, uniform})
        seq = torch.tensor([ids], device=model.device)
        idx = torch.tensor(ix, device=model.device)
        with route(model, W8, 24):
            z = (
                model(input_ids=seq[:, :-1], logits_to_keep=idx, use_cache=False)
                .logits[0]
                .float()
            )
        nll = dict(
            zip(
                ix,
                (
                    -z.log_softmax(-1).gather(-1, seq[0, idx + 1, None]).squeeze(-1)
                ).tolist(),
                strict=True,
            )
        )
        matched = min(nearby, key=lambda j: (abs(nll[j] - nll[at]), abs(j - at), j))
        pos = dict(zip(LEARNED, (at, uniform, matched), strict=True))
        choices[str(i)] = {
            "id": r["id"],
            "first": start,
            "winner": q["winner_token"],
            "loser": q["loser_token"],
            "positions": pos,
            "nll": {a: nll[j] for a, j in pos.items()},
        }
    assert len(eligible) == 40
    order = random.Random(spec["schedule_seed"])
    order.shuffle(other_math)
    order.shuffle(other_text)
    epochs = []
    for e in range(spec["epochs"]):
        panel = (
            eligible
            + other_math[40 * e : 40 * (e + 1)]
            + other_text[40 * e : 40 * (e + 1)]
        )
        order.shuffle(panel)
        assert len(set(panel)) == 120
        epochs.append(panel)
    freeze(PLAN, {"design_sha256": sha(DESIGN), "choices": choices, "epochs": epochs})
    print("selected", len(choices), flush=True)


def worker(site, arms):
    model, tok = load()
    spec = read(DESIGN)
    for arm in arms:
        if arm in LEARNED:
            ck = install(model, arm, ROOT)
        elif arm == "uniform":
            ck = install(model, arm)
        else:
            ck = None
        for panel in PANELS:
            if panel == "prior" and arm not in LEARNED:
                continue
            for q in spec["panels"][panel]:
                if q["site"] != site:
                    continue
                f = ROOT / panel / arm / f"{q['id']}.json"
                if f.exists():
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                with f.with_suffix(".claim").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not f.exists():
                        r = generate(
                            model,
                            tok,
                            q,
                            "W0" if arm == "W0" else "W8",
                            max_new_tokens=2048,
                            record_span=(0, 2048) if panel == "new" else None,
                        )
                        save(
                            f, {**r, "arm": arm, "site": site, "checkpoint_sha256": ck}
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "select", "local", "diamond", "x570"))
    p.add_argument(
        "mode", nargs="?", choices=("base-a", "base-b", "run-a", "run-b", "run-c")
    )
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "select":
        select()
    else:
        orders = {
            "base-a": ("W8", "W0", "uniform"),
            "base-b": ("W0", "W8", "uniform"),
            "run-a": LEARNED,
            "run-b": LEARNED[1:] + LEARNED[:1],
            "run-c": LEARNED[2:] + LEARNED[:2],
        }
        worker(a.action, orders[a.mode])
