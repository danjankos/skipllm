"""Independent acquisition of single-token repair and protection labels for full-depth W8."""

import argparse
import time

from writer_action_study import OLD, POLICY
from writer_followup import read
from writer_onpolicy import PARENT, worker_base, worker_sites
from writer_protection import ACTION, ON, train
from writer_protection_seeds import DESIGN as SEEDS
from writer_protection_seeds import (
    ORDERS,
    ORIGINAL,
    ORIGINAL_DESIGN,
    ORIGINAL_PLAN,
    generate_arm,
)
from writer_protection_seeds import ROOT as SEED_ROOT
from writer_task_policy import freeze, fresh_panel, sha

ROOT = ORIGINAL / "independent-labels"
DESIGN = ROOT / "design.json"
SCOPES = ("repair", "protected", "matched")
ORD = ("original", *ORDERS)
LABELS = tuple(
    f"{batch}-{arm}-{s}" for batch in ("old", "new") for s in ORD for arm in SCOPES
)
BASES = ("W0", "verified")


def prepare():
    old = read(ORIGINAL_DESIGN)
    history = [
        q
        for f in (ORIGINAL_DESIGN, ACTION, ON, POLICY)
        for q in read(f)["panels"].values()
    ]
    history.append(read(SEEDS)["fresh"])
    train_ids = {r["id"] for r in read(OLD / "train.json") if r["kind"] != "c4"}
    fresh, gold = fresh_panel(train_ids, history, 1280, 27112921)
    assert len({q["id"] for q in fresh}) == 1280 and not (
        {q["id"] for q in fresh} & (train_ids | {q["id"] for p in history for q in p})
    )
    panels = {"acquire": fresh[:768], "eval": fresh[768:]}
    for p, qs in panels.items():
        freeze(
            ROOT / (p + "-gold.json"), {str(q["id"]): gold[str(q["id"])] for q in qs}
        )
    freeze(
        DESIGN,
        {
            "seed": 27112921,
            "selection_seed": 27112922,
            "panels": panels,
            "rehearsal_sha256": old["rehearsal_sha256"],
            "epochs": 4,
            "lr": old["lr"],
            "ce_weight": old["ce_weight"],
            "warm_sha256": old["warm_sha256"],
            "weights": old["warm_sha256"],
            "prior_reports": [
                sha(SEED_ROOT / "report.json"),
                sha(SEED_ROOT / "repair-control/report.json"),
            ],
            "old_plan_sha256": sha(ORIGINAL_PLAN),
            "new_order_template": {s: sha(SEED_ROOT / s / "plan.json") for s in ORDERS},
            "selection": "Collect both native-one-token interventions on all 768 actual student trajectories where the original arithmetic/word candidates exist. Sample without replacement with fixed seed from correctness flips, target 16 arithmetic plus 11 word rescues and 7 arithmetic plus 7 word protects. If a kind is short fill within the same direction from the other kind. If total is short use unique neutral prefixes for KL-only slots and report counts. Keep a separate stable control for each protect, initially and finally correct under that same single-token intervention. All stable control questions distinct and outside the set of any changed question; match kind, GPU and native correctness and minimize location /64 and student gap distance as previously. Maximize feasible matches before sampling protects. Choose labels without evaluating held-out model outcomes.",
            "training": "Replace old label examples slot by slot, preserving their supervision kind/direction where available. Identical per-epoch rehearsal examples, target slots, learning-rate schedules, frozen start, final-checkpoint rule and three orders. New and old label prefixes have different lengths; input tokens need not match across label batches. Within every batch and order all three arms read exactly the same sequences. Train 9 new checkpoints, compare to the original 9 saved checkpoints.",
            "primary": "On the locked fresh 512 math questions compare protected vs matched trained on NEW labels: (1) among starting W8 correct questions, proportion preserved at all three orders, (2) overall numeric correctness averaged over the same orders. Paired question bootstrap, Bonferroni simultaneous 95% for the two outcomes conditional on these orders. Repeat by OLD acquisition as a secondary concurrent comparison, paired changes of the protection-minus-matched effect between batches, and repair-only vs warm. Also report gains/losses, exact numeric agreement with native, unresolved/truncations. Full 24 layers greedy 2048. No selection or official-test evaluation.",
        },
    )


def weights(label):
    if label in BASES:
        return PARENT, label
    batch, arm, s = label.split("-")
    if batch == "new":
        return ROOT / s, arm
    if s == "original":
        return ORIGINAL, arm
    return (SEED_ROOT / "repair-control" / s if arm == "repair" else SEED_ROOT / s), arm


def acquire(site, slot):
    for a in BASES if slot % 2 == 0 else BASES[::-1]:
        worker_base(site, a, root=ROOT, design=DESIGN, panels=("acquire",))
    for phase in ("select", "force"):
        worker_sites(site, phase, root=ROOT, design=DESIGN, panels=("acquire",))


def evaluate(site, slot, batch):
    arms = (
        [*BASES, *[a for a in LABELS if a.startswith("old-")]]
        if batch == "old"
        else [a for a in LABELS if a.startswith("new-")]
    )
    n = slot % len(arms)
    pending = arms[n:] + arms[:n]
    cfg = read(DESIGN)
    fingerprint = sha(DESIGN)
    while pending:
        available = [
            a
            for a in pending
            if a in BASES or (weights(a)[0] / (weights(a)[1] + "-train.json")).exists()
        ]
        if not available:
            time.sleep(3)
            continue
        a = available[0]
        pending.remove(a)
        generate_arm(
            site,
            a,
            ("eval",),
            ROOT,
            fingerprint,
            weights(a),
            get_questions=cfg["panels"].__getitem__,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train", "local", "diamond", "x570"))
    p.add_argument("mode", nargs="?")
    p.add_argument("slot", nargs="?")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "train":
        if a.mode not in ORD or a.slot not in SCOPES:
            p.error("choose an order and arm")
        train(
            a.slot,
            folder=ROOT / a.mode,
            design=DESIGN,
            plan_file=ROOT / a.mode / "plan.json",
        )
    elif a.mode == "acquire":
        acquire(a.action, int(a.slot))
    elif a.mode in ("old", "new"):
        evaluate(a.action, int(a.slot), a.mode)
    else:
        p.error("choose acquire, old, or new")
