"""Paired reruns of protection and matched supervision with fixed data and new training orders."""

import argparse
import random
import time
from functools import cache

from writer_action_study import OLD, POLICY, claim
from writer_followup import LAYOUTS, generate, read, save
from writer_placement import load
from writer_protection import ACTION, ON, PARENT, train
from writer_protection import DESIGN as ORIGINAL_DESIGN
from writer_protection import PLAN as ORIGINAL_PLAN
from writer_protection import ROOT as ORIGINAL
from writer_protection_transfer import SPEC as SVAMP
from writer_task_policy import freeze, fresh_panel, install, sha

ROOT = ORIGINAL / "order-seeds"
DESIGN = ROOT / "design.json"
ORDERS = {"a": 27112911, "b": 27112912}
SCOPES = ("protected", "matched")
RERUNS = tuple(f"{a}-{s}" for s in ORDERS for a in SCOPES)
BASES = ("W0", "verified", *SCOPES)
PANELS = ("repeat768", "fresh512", "previous384", "svamp396")


def prepare():
    parent = read(ORIGINAL_DESIGN)
    plan = read(ORIGINAL_PLAN)
    assert plan["design_sha256"] == sha(ORIGINAL_DESIGN)
    prior = [
        qs
        for f in (ORIGINAL_DESIGN, ACTION, ON, POLICY)
        for qs in read(f)["panels"].values()
    ]
    trained = {r["id"] for r in read(OLD / "train.json") if r["kind"] != "c4"}
    fresh, gold = fresh_panel(trained, prior, 512, 27112913)
    assert not {q["id"] for q in fresh} & (
        trained | {q["id"] for qs in prior for q in qs}
    )
    freeze(ROOT / "fresh-gold.json", gold)
    freeze(
        DESIGN,
        {
            "original_design": sha(ORIGINAL_DESIGN),
            "original_plan": sha(ORIGINAL_PLAN),
            "original_report": sha(ORIGINAL / "combined-report.json"),
            "svamp_design": sha(SVAMP),
            "warm_sha256": parent["warm_sha256"],
            "rehearsal_sha256": parent["rehearsal_sha256"],
            "epochs": parent["epochs"],
            "lr": parent["lr"],
            "ce_weight": parent["ce_weight"],
            "order_seeds": ORDERS,
            "fresh_seed": 27112913,
            "fresh": fresh,
            "original_models": {
                a: sha(ORIGINAL / (a + ".safetensors")) for a in SCOPES
            },
            "protocol": "Two paired training-order replications. Independently permute the original sequence order within each epoch. Every epoch has exactly the original 55 target, 55 C4 and 55 math entries, with bit-identical target prefixes, weights, LR schedule and supervision masks. Within each replication both arms use the same permutation. Final checkpoints only. Four original frozen evaluations: repeat the previous primary 768, use a disjoint fresh train-split panel of 512, and retain the older 384 and 198 SVAMP families as secondary. Fresh panel also evaluates the original two checkpoints, native and warm. Full 24 layers, greedy 2048 and original device assignment.",
            "primary": "Two primary contrasts: protected minus matched final numeric accuracy averaged over the two new orders only on repeat768 and fresh512. Paired bootstrap questions with both seeds kept together, Bonferroni simultaneous 95% across the two panels, conditional on the two orders. Also report each order separately, gains and losses vs warm, numeric agreement vs native, retention and recovery, and the originally observed order separately. No checkpoint chosen on any panel. Keep the 263 confirmation questions sealed.",
        },
    )
    for s, seed in ORDERS.items():
        rng = random.Random(seed)
        epochs = []
        for old in plan["epochs"]:
            shuffled = list(old)
            rng.shuffle(shuffled)
            assert shuffled != old and sorted(shuffled) == sorted(old)
            epochs.append(shuffled)
        freeze(
            ROOT / s / "plan.json",
            {**plan, "design_sha256": sha(DESIGN), "epochs": epochs},
        )


@cache
def questions(panel):
    if panel == "fresh512":
        return read(DESIGN)["fresh"]
    if panel == "svamp396":
        return read(SVAMP)["questions"]
    return read(ORIGINAL_DESIGN)["panels"][
        {"repeat768": "new", "previous384": "previous"}[panel]
    ]


def scopes(panel):
    return (*RERUNS, *BASES) if panel == "fresh512" else RERUNS


def checkpoint(label):
    if label in RERUNS:
        a, s = label.split("-")
        return ROOT / s, a
    return (PARENT if label == "verified" else ORIGINAL), label


def rerun(label):
    folder, arm = checkpoint(label)
    train(arm, folder=folder, design=DESIGN, plan_file=folder / "plan.json")


def worker(site, slot):
    # Each process consumes disjoint files under per-question locks. An available
    # baseline can use the GPU while the four new checkpoints are being published.
    weighted_order = ("W0", "verified", "protected", "matched", *RERUNS)
    pivot = slot % len(weighted_order)
    waiting = list(weighted_order[pivot:] + weighted_order[:pivot])
    fingerprint = sha(DESIGN)
    while waiting:
        available = [
            a
            for a in waiting
            if a not in RERUNS
            or (checkpoint(a)[0] / (checkpoint(a)[1] + "-train.json")).exists()
        ]
        if not available:
            time.sleep(3)
            continue
        label = available[0]
        waiting.remove(label)
        panels = [p for p in PANELS if label in scopes(p)]
        generate_arm(site, label, panels, ROOT, fingerprint, checkpoint(label))


def generate_arm(
    site, label, panels, folder, fingerprint, weight_source, *, get_questions=questions, layout=None
):
    work = [
        (p, q, folder / "raw" / p / label / (str(q["id"]) + ".json"))
        for p in panels
        for q in get_questions(p)
        if q["site"] == site
    ]
    if all(f.exists() for _, _, f in work):
        return
    model, tok = load()
    digest = None
    route_name = layout or ("W0" if label == "W0" else "W8")
    if route_name not in LAYOUTS:
        raise ValueError(f"Unknown writer layout {route_name}")
    if weight_source is None and label != route_name:
        raise ValueError(f"Missing writer checkpoint for {label}")
    if label != "W0" and weight_source is not None:
        bank, a = weight_source
        digest = install(model, a, bank)
    for panel, q, f in work:
        if f.exists():
            continue
        with claim(f) as own:
            if own:
                raw = generate(
                    model,
                    tok,
                    q,
                    route_name,
                    max_new_tokens=2048,
                )
                save(
                    f,
                    {
                        **raw,
                        "arm": label,
                        "site": site,
                        "panel": panel,
                        "checkpoint_sha256": digest,
                        "design_sha256": fingerprint,
                    },
                )
    del model, tok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("prepare", "train", "text", "local", "diamond", "x570")
    )
    p.add_argument("target", nargs="?")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action in ("train", "text"):
        if args.target not in RERUNS:
            p.error("supply one of the four paired rerun checkpoints")
        if args.action == "train":
            rerun(args.target)
        else:
            from writer_task_train import text_eval

            root, name = checkpoint(args.target)
            text_eval(name, root)
    else:
        worker(args.action, int(args.target))
