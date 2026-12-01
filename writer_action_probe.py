"""Replay matched decisions and check whether trained Writers can follow them during free generation."""

import argparse
from fractions import Fraction

import torch

from writer_action_study import (
    BASE,
    CASES,
    DESIGN,
    LEARNED,
    OLD,
    PLAN,
    PREVIOUS_ROOT,
    ROOT,
    claim,
)
from writer_followup import generate, read, save
from writer_fork_margin import probe
from writer_placement import load
from writer_task_policy import install, sha

PROBES = ROOT / "probe-design.json"


def prepare():
    from writer_task_policy import freeze

    train_items = read(CASES)["cases"].copy()
    for q in read(PREVIOUS_ROOT / "warm-training-errors.json")["cases"]:
        train_items.append(
            {
                **q,
                "w8_next": q["warm_next"],
                "native_tokens": [] if q["native_next"] is None else [q["native_next"]],
            }
        )
    groups = {"fit": train_items, "dev": read(ROOT / "dev-forks.json")["cases"]}
    freeze(
        PROBES,
        {
            "plan_sha256": sha(PLAN),
            "groups": {
                k: [q for q in rows if q["w8_next"] is not None and q["native_tokens"]]
                for k, rows in groups.items()
            },
            "terminal": {
                k: [
                    q["id"]
                    for q in rows
                    if q["w8_next"] is None or not q["native_tokens"]
                ]
                for k, rows in groups.items()
            },
        },
    )


@torch.inference_mode()
def worker(site, baseline_only=False):
    model, tok = load()
    data = read(PROBES)
    for arm in BASE if baseline_only else (*BASE, *LEARNED):
        ck = (
            None
            if arm == "W0"
            else install(model, arm, OLD if arm == "uniform" else ROOT)
        )
        for p, questions in data["groups"].items():
            for q in questions:
                if q["site"] != site:
                    continue
                f = ROOT / "probe" / p / arm / f"{q['id']}.json"
                if not f.exists():
                    with claim(f) as owned:
                        if owned:
                            r = probe(model, arm, q, site, ck)
                            if arm in BASE:
                                assert r["prefix_argmax_mismatches"] == 0 and r[
                                    "global_top1"
                                ] == (
                                    q["w8_next"]
                                    if arm == "uniform"
                                    else q["native_tokens"][0]
                                )
                            save(f, r)
                if p == "fit" and arm in LEARNED:
                    f = ROOT / "fit" / arm / f"{q['id']}.json"
                    if f.exists():
                        continue
                    with claim(f) as owned:
                        if owned:
                            r = generate(
                                model,
                                tok,
                                q,
                                "W8",
                                max_new_tokens=2048,
                                record_span=(0, 2048),
                            )
                            save(
                                f,
                                {
                                    **r,
                                    "arm": arm,
                                    "site": site,
                                    "checkpoint_sha256": ck,
                                },
                            )


def samples(partial):
    from writer_action_score import checked

    for q in read(PROBES)["groups"]["fit"]:
        for arm in LEARNED:
            f = ROOT / "fit" / arm / f"{q['id']}.json"
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["arm"] == arm
                and r["checkpoint_sha256"]
                == read(ROOT / (arm + "-train.json"))["checkpoint_sha256"]
            )
            yield checked(q, r)


def report():
    from writer_action_score import scores
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    cfg = read(DESIGN)
    plan = read(PLAN)
    spec = read(PROBES)
    assert spec["plan_sha256"] == sha(PLAN)
    blind = blind_readings()
    dev = read(ROOT / "dev-scores.json")["rows"]
    forced = scores("dev-forced", ("native-one",))
    if forced is None:
        return False
    gold = read(ROOT / "calibration-gold.json") | {
        i: v["gold"] for i, v in read(OLD / "training-divergence.json")["rows"].items()
    }
    trained = {r["id"]: r for r in plan["rows"]}
    fit = {a: {} for a in LEARNED}
    for q, r, k in samples(False):
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        fit[r["arm"]][q["id"]] = {
            "answer": v["answer"],
            "key": k,
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[str(q["id"])]),
        }
    panels = {}
    for p, qs in spec["groups"].items():
        data = {a: {} for a in (*BASE, *LEARNED)}
        for q in qs:
            i = q["id"]
            warm = q["group"] == "preserve"
            changed = (
                trained[i]["verified"]
                if p == "fit"
                else forced["native-one"][i]["correct"] != warm
            )
            for a, arm_rows in data.items():
                v = read(ROOT / "probe" / p / a / f"{i}.json")
                digest = (
                    None
                    if a == "W0"
                    else cfg["warm_sha256"]
                    if a == "uniform"
                    else read(ROOT / (a + "-train.json"))["checkpoint_sha256"]
                )
                assert (v["arm"], v["id"], v["site"], v["checkpoint_sha256"]) == (
                    a,
                    i,
                    q["site"],
                    digest,
                )
                arrived = v["prefix_argmax_mismatches"] == 0
                first = v["global_top1"] == v["winner_token"]
                if p == "dev" or a in LEARNED:
                    raw = read(ROOT / p / a / f"{i}.json")
                    tokens = raw["span_token_ids"]
                    d = q["at"]
                    assert arrived == (len(tokens) >= d and tokens[:d] == q["shared"])
                    assert (arrived and first) == (
                        len(tokens) > d
                        and tokens[:d] == q["shared"]
                        and tokens[d] == v["winner_token"]
                    )
                c = (
                    dev[a][str(i)]
                    if p == "dev"
                    else fit[a][i]
                    if a in LEARNED
                    else {"correct": warm if a == "uniform" else not warm}
                )
                arm_rows[i] = {
                    **c,
                    "arrived": arrived,
                    "first": first,
                    "winner_spontaneous": arrived and first,
                    "margin": v["winner_minus_loser"],
                    "changed": changed,
                    "direction": q["group"],
                }
        strata = {}
        for label in (
            "all",
            "verified",
            "neutral",
            "recover",
            "preserve",
            "verified-recover",
            "verified-preserve",
        ):
            ids = [
                i
                for i, v in data["uniform"].items()
                if label == "all"
                or (label == "verified" and v["changed"])
                or (label == "neutral" and not v["changed"])
                or label == v["direction"]
                or (v["changed"] and label == "verified-" + v["direction"])
            ]
            if not ids:
                continue
            strata[label] = {
                "n": len(ids),
                "arms": {
                    a: {
                        k: sum(d[i][k] for i in ids)
                        for k in ("correct", "first", "arrived", "winner_spontaneous")
                    }
                    for a, d in data.items()
                },
                "pairs": {
                    a + " vs " + b: math_pair(data[a], data[b], ids)
                    for a, b in (("verified", "uniform"), ("verified", "observed"))
                },
            }
        panels[p] = {"strata": strata, "rows": data}
    save(
        ROOT / "probe-scores.json",
        {
            "panels": panels,
            "heldout_interventions": forced["native-one"],
            "terminal": spec["terminal"],
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "report", "local", "diamond", "x570"))
    p.add_argument("--baseline-only", action="store_true")
    args = p.parse_args()
    a = args.action
    if a == "prepare":
        prepare()
    elif a == "report":
        print(report())
    else:
        worker(a, args.baseline_only)
