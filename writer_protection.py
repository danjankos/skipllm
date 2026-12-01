"""Matched protection supervision for on-policy Writer errors, with full-depth math evaluation."""

import argparse
import random
import time
from collections import Counter
from functools import cache

from writer_action_study import DESIGN as ACTION
from writer_action_study import OLD, POLICY, claim
from writer_followup import generate, read, save
from writer_onpolicy import DESIGN as ON
from writer_onpolicy import PARENT
from writer_onpolicy import ROOT as OP
from writer_onpolicy_banks import FOLDER as BANKS
from writer_placement import load
from writer_task_policy import freeze, fresh_panel, install, sha

ROOT = OP / "protection"
DESIGN = ROOT / "design.json"
PLAN = ROOT / "train-plan.json"
PROBE = ROOT / "probe-design.json"
TRAINED = ("repair", "protected", "matched")
COMPARATORS = ("W0", "verified", "gdn-only")
ARMS = (*COMPARATORS, *TRAINED)


def make_plan(cfg, records):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    qs = {q["id"]: q for q in read(ON)["panels"]["acquire"]}
    outcomes = records["rows"]
    changed = records["actionable_labels"]
    used = {r["id"] for r in changed}
    preserve = [r for r in changed if r["direction"] == "preserve"]
    candidates = sorted(set(qs) - used)
    costs = np.full((len(preserve), len(candidates)), np.inf)

    @cache
    def margin(i, k):
        r = read(OP / "acquire" / k / f"{i}.json")
        return r["student_margin"]

    for n, r in enumerate(preserve):
        i, k = r["id"], r["kind"]
        for j, other in enumerate(candidates):
            v = outcomes[k][str(other)]
            if (
                v["position"] is None
                or not v["correct"]
                or not outcomes["verified"][str(other)]["correct"]
                or qs[i]["site"] != qs[other]["site"]
                or outcomes["W0"][str(i)]["correct"]
                != outcomes["W0"][str(other)]["correct"]
            ):
                continue
            costs[n, j] = abs(v["position"] - r["at"]) / 64 + abs(
                margin(i, k) - margin(other, k)
            )
    ix, js = linear_sum_assignment(costs)
    assert list(ix) == list(range(len(preserve))) and np.isfinite(costs[ix, js]).all()
    rows = []

    def decision(i, k, group):
        point = read(OP / "acquire" / "selection" / f"{i}.json")["items"][k]
        base = read(OP / "acquire" / "verified" / f"{i}.json")
        at = point["at"]
        assert (
            base["checkpoint_sha256"] == cfg["warm_sha256"]
            and base["span_token_ids"][at] == point["warm"] != point["teacher"]
        )
        target = point["teacher"] if group == "recover" else point["warm"]
        return {
            "id": i,
            "kind": k,
            "group": group,
            "at": at,
            "target": target,
            "student": point["warm"],
            "teacher": point["teacher"],
            "ids": qs[i]["ids"] + base["span_token_ids"][:at] + [target],
            "student_sha256": base["generated_ids_sha256"],
        }

    for r in changed:
        row = decision(r["id"], r["kind"], r["direction"])
        assert (r["at"], r["winner"], r["student_sha256"]) == (
            row["at"],
            row["target"],
            row["student_sha256"],
        )
        rows.append(row)
    for n, j in zip(ix, js, strict=True):
        partner = preserve[n]
        row = decision(candidates[j], partner["kind"], "stable")
        rows.append(
            {**row, "paired_id": partner["id"], "matching_cost": float(costs[n, j])}
        )
    archive = read(OLD / "train.json")
    past = read(OLD / "training-divergence.json")["rows"]
    pools = {
        "text": [i for i, r in enumerate(archive) if r["kind"] == "c4"],
        "math": [
            i
            for i, r in enumerate(archive)
            if r["kind"] != "c4"
            and past[str(r["id"])]["w8_correct"]
            and past[str(r["id"])]["w0_correct"]
        ],
    }
    rng = random.Random(cfg["seed"])
    epochs = []
    for _ in range(cfg["epochs"]):
        order = [["target", i] for i in range(len(rows))]
        for name, pool in pools.items():
            order.extend([name, i] for i in rng.sample(pool, len(rows)))
        rng.shuffle(order)
        epochs.append(order)
    freeze(
        PLAN,
        {
            "design_sha256": sha(DESIGN),
            "rows": rows,
            "epochs": epochs,
            "per_epoch": dict(Counter(r["group"] for r in rows)),
        },
    )


def prepare():
    prev, op, early = map(read, (ACTION, ON, POLICY))
    archive = read(OLD / "train.json")
    excluded = [
        *prev["panels"].values(),
        *op["panels"].values(),
        *early["panels"].values(),
    ]
    qs, gold = fresh_panel(
        {r["id"] for r in archive if r["kind"] != "c4"}, excluded, 768, 27112901
    )
    fresh_ids = {q["id"] for q in qs}
    assert not fresh_ids & {q["id"] for rows in excluded for q in rows}
    labels = read(OP / "acquire-scores.json")
    cfg = {
        "seed": 27112902,
        "panel_seed": 27112901,
        "epochs": 4,
        "lr": 1e-5,
        "ce_weight": 0.25,
        "warm_sha256": op["weights"],
        "gdn_sha256": sha(BANKS / "gdn-only.safetensors"),
        "labels_sha256": sha(OP / "acquire-scores.json"),
        "rehearsal_sha256": sha(OLD / "train.json"),
        "panels": {"new": qs, "previous": op["panels"]["fresh"]},
        "design": "Same verified W8, full 24 layers, same 19,005,440 Writer parameters. All three arms visit every labeled and matched prefix, same C4/math rehearsal, deterministic order, 32 warm-KL anchors, final checkpoint at epoch 4. All supervise every causal repair. Protected additionally reinforces all causal preserve sites. Matched instead reinforces an equal number of student tokens on originally correct questions still correct under the same intervention. One distinct control question per preserve site; same token category, GPU type and native correctness. Minimum-cost matching on absolute site offset /64 plus absolute student logit gap difference. One training run per arm.",
        "primary": "On 768 previously unused train-split questions compare protected vs matched: overall numeric correctness and retention among questions the frozen starting model answers correctly, with Bonferroni paired bootstrap intervals for these two estimands. Report gains/losses vs starting model, repair-only ablation, unchanged native and GDN-only comparators. Previous independent 384 now secondary, unchanged prompts, device, and 2048-token greedy cap. No official test evaluation.",
    }
    freeze(ROOT / "new-gold.json", gold)
    freeze(DESIGN, cfg)
    make_plan(cfg, labels)


def train(arm, *, folder=ROOT, design=DESIGN, plan_file=PLAN):
    from writer_fork_train import train_sequence

    cfg = read(design)
    plan = read(plan_file)
    assert sha(design) == plan["design_sha256"] and cfg["rehearsal_sha256"] == sha(
        OLD / "train.json"
    )
    archive = read(OLD / "train.json")
    groups = {
        "repair": {"recover"},
        "protected": {"recover", "preserve"},
        "matched": {"recover", "stable"},
    }[arm]

    def sample(v):
        k, i = v
        if k == "target":
            r = plan["rows"][i]
            return r["ids"], 0, len(r["ids"]) - 2, r["group"] in groups
        r = archive[i]
        return r["ids"], r["positions"][0], None, False

    order = [v for epoch in plan["epochs"] for v in epoch]
    targets = cfg["epochs"] * sum(r["group"] in groups for r in plan["rows"])
    train_sequence(
        arm,
        folder,
        design,
        plan_file,
        cfg["warm_sha256"],
        order,
        sample,
        cfg["lr"],
        cfg["ce_weight"],
        32,
        len(order),
        targets,
        warm_arm="verified",
        warm_folder=PARENT,
    )


def configure(model, arm, cfg):
    if arm == "W0":
        return None
    folder = BANKS if arm == "gdn-only" else PARENT if arm == "verified" else ROOT
    digest = install(model, arm, folder)
    if arm in COMPARATORS:
        assert digest == cfg["warm_sha256" if arm == "verified" else "gdn_sha256"]
    return digest


def worker(site, arm):
    cfg = read(DESIGN)
    model, tok = load()
    digest = configure(model, arm, cfg)
    panels = ["new", "previous", "fit"] if arm in TRAINED else ["new"]
    for p in panels:
        qs = cfg["panels"][p] if p != "fit" else read(PROBE)["fit"]["questions"]
        for q in qs:
            if q["site"] != site:
                continue
            f = ROOT / p / arm / f"{q['id']}.json"
            if f.exists():
                continue
            with claim(f) as own:
                if own:
                    raw = generate(
                        model,
                        tok,
                        q,
                        "W0" if arm == "W0" else "W8",
                        max_new_tokens=2048,
                        record_span=(0, 2048) if p != "new" else None,
                    )
                    save(
                        f,
                        {**raw, "site": site, "arm": arm, "checkpoint_sha256": digest},
                    )


def pipeline(site, slot):
    n = slot % len(TRAINED)
    baseline = COMPARATORS[n:] + COMPARATORS[:n]
    learners = TRAINED[n:] + TRAINED[:n]
    order = learners + baseline if slot == 3 else baseline + learners
    for arm in order:
        if arm in TRAINED:
            while not (ROOT / (arm + "-train.json")).exists() or not PROBE.exists():
                time.sleep(4)
        worker(site, arm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("prepare", "train", "local", "diamond", "x570", "text")
    )
    p.add_argument("arm", nargs="?", choices=(*ARMS, "p0", "p1", "p2", "p3"))
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif not args.arm:
        p.error("specify the model arm")
    elif args.action in ("train", "text") and args.arm not in TRAINED:
        p.error("train and text require a trained arm")
    elif args.action == "train":
        train(args.arm)
    elif args.action == "text":
        from writer_task_train import text_eval

        text_eval(args.arm, ROOT)
    elif args.arm in ("p0", "p1", "p2", "p3"):
        pipeline(args.action, int(args.arm[1]))
    else:
        worker(args.action, args.arm)
