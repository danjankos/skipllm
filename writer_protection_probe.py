"""Check protected decisions at fixed histories, spontaneous generation, and final math outcomes."""

import argparse
from collections import Counter
from statistics import mean, median

import torch

from writer_followup import read, save
from writer_fork_margin import probe
from writer_placement import load
from writer_protection import (
    DESIGN,
    OP,
    PLAN,
    PROBE,
    ROOT,
    TRAINED,
    claim,
    configure,
    freeze,
    sha,
)


def prepare():
    op = read(OP / "design.json")
    train = read(PLAN)
    panels = {}
    for name, p in (("fit", "acquire"), ("previous", "fresh")):
        qs = {q["id"]: q for q in op["panels"][p]}
        if name == "fit":
            labels = [(r["id"], r["kind"], r["group"]) for r in train["rows"]]
        else:
            scores = read(OP / "fresh-scores.json")["rows"]
            labels = [
                (
                    int(i),
                    k,
                    "preserve" if scores["verified"][i]["correct"] else "recover",
                )
                for k in ("arithmetic", "word")
                for i, r in scores[k].items()
                if r["correct"] != scores["verified"][i]["correct"]
            ]
        entries = []
        for i, k, g in labels:
            pt = read(OP / p / "selection" / f"{i}.json")["items"][k]
            base = read(OP / p / "verified" / f"{i}.json")
            at = pt["at"]
            tokens = base["span_token_ids"]
            assert tokens[at] == pt["warm"] != pt["teacher"]
            entries.append(
                {
                    "id": i,
                    "kind": k,
                    "label": g,
                    "group": "recover" if g == "recover" else "preserve",
                    "at": at,
                    "shared": tokens[:at],
                    "w8_next": pt["warm"],
                    "native_tokens": [pt["teacher"]],
                    "student_tokens_sha256": base["generated_ids_sha256"],
                }
            )
        panels[name] = {
            "questions": [qs[i] for i in sorted({r["id"] for r in entries})],
            "entries": entries,
        }
    freeze(PROBE, {"plan_sha256": sha(PLAN), **panels})


@torch.inference_mode()
def worker(site):
    spec = read(PROBE)
    cfg = read(DESIGN)
    model, _ = load()
    for a in ("verified", *TRAINED):
        digest = configure(model, a, cfg)
        for p in ("fit", "previous"):
            qs = {q["id"]: q for q in spec[p]["questions"]}
            for r in spec[p]["entries"]:
                q = qs[r["id"]]
                if q["site"] != site:
                    continue
                f = ROOT / "probe" / p / a / f"{r['id']}-{r['kind']}.json"
                if f.exists():
                    continue
                with claim(f) as own:
                    if own:
                        v = probe(model, a, {**q, **r}, site, digest, with_nll=True)
                        if a == "verified":
                            assert (
                                v["prefix_argmax_mismatches"] == 0
                                and v["global_top1"] == r["w8_next"]
                            )
                        save(
                            f,
                            {
                                **v,
                                "label": r["label"],
                                "kind": r["kind"],
                                "probe_sha256": sha(PROBE),
                            },
                        )


def report():
    spec = read(PROBE)
    cfg = read(DESIGN)
    contexts = {}
    for p, op_panel in (("fit", "acquire"), ("previous", "fresh")):
        d = read(ROOT / (p + "-scores.json"))
        arms = ("verified", *TRAINED)
        out = {}
        unique = {}
        logits = {}
        for a in arms:
            for e in spec[p]["entries"]:
                i = e["id"]
                label = e["label"]
                f = ROOT / "probe" / p / a / f"{i}-{e['kind']}.json"
                v = read(f)
                expected = (
                    cfg["warm_sha256"]
                    if a == "verified"
                    else read(ROOT / (a + "-train.json"))["checkpoint_sha256"]
                )
                assert (
                    v["checkpoint_sha256"] == expected
                    and v["probe_sha256"] == sha(PROBE)
                    and v["id"] == i
                )
                raw = read(
                    (OP / op_panel if a == "verified" else ROOT / p) / a / f"{i}.json"
                )
                tokens = raw["span_token_ids"]
                at = e["at"]
                reached = tokens[:at] == e["shared"]
                assert reached == (v["prefix_argmax_mismatches"] == 0)
                if reached and len(tokens) > at:
                    assert v["global_top1"] == tokens[at]
                natural = (
                    len(tokens) > at and reached and tokens[at] == v["winner_token"]
                )
                cell = out.setdefault(label, {}).setdefault(a, Counter())
                cell.update(
                    {
                        "sites": 1,
                        "fixed_target": v["global_top1"] == v["winner_token"],
                        "spontaneous_target": natural,
                        "prefix_reached": reached,
                    }
                )
                unique.setdefault((label, a), set()).add(i)
                logits.setdefault((label, a), []).append(
                    (v["winner_nll"], v["winner_minus_loser"])
                )
        for (label, a), ids in unique.items():
            out[label][a].update(
                {
                    "questions": len(ids),
                    "correct_questions": sum(
                        d["rows"][a][str(i)]["correct"] for i in ids
                    ),
                }
            )
            measurements = logits[label, a]
            out[label][a]["mean_target_nll"] = mean(v[0] for v in measurements)
            out[label][a]["median_target_margin"] = median(v[1] for v in measurements)
        contexts[p] = out
    save(ROOT / "probe-scores.json", {"design_sha256": sha(PROBE), "panels": contexts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("prepare", "report", "local", "diamond", "x570")
    )
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "report":
        report()
    else:
        worker(action)
