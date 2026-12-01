"""Counterbalance two unevaluated equations for the same story and two target questions."""

import argparse
from collections import defaultdict

import numpy as np

from writer_equation_training import BASE, KINDS, LEARNED, layout, source
from writer_equation_training import DESIGN as PARENT_DESIGN
from writer_equation_training import ROOT as PARENT
from writer_followup import LAYOUTS, read, route, save
from writer_placement import MODEL, load
from writer_task_policy import freeze, install, sha

ROOT = PARENT / "choice"
DESIGN = ROOT / "design.json"
PANELS = ("direct", "transfer")
SITES = ("local", "diamond", "x570")
ARMS = (*BASE, *LEARNED)


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    labels = [tok.encode(s, add_special_tokens=False) for s in (" A", " B")]
    assert all(len(x) == 1 for x in labels) and labels[0] != labels[1]
    cfg = read(PARENT_DESIGN)
    prompts = []
    for p in PANELS:
        groups = defaultdict(list)
        for q in cfg["panels"][p]:
            groups[q["case"]].append(q)
        for case, qs in groups.items():
            a, b = sorted(qs, key=lambda q: q["alternate"])
            assert (
                a["numbers"] == b["numbers"]
                and a["site"] == b["site"]
                and a["equation"] != b["equation"]
            )
            for q in (a, b):
                for rev, opts in enumerate(((a, b), (b, a))):
                    text = (
                        q["question"]
                        + "\nWhich calculation answers this question? Choose A or B.\nA. "
                        + opts[0]["equation"]
                        + "\nB. "
                        + opts[1]["equation"]
                    )
                    ids = tok.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_dict=False,
                    )
                    stem = "The requested calculation is option"
                    suffix = tok.encode(stem, add_special_tokens=False)
                    assert all(
                        tok.encode(stem + x, add_special_tokens=False) == suffix + lab
                        for x, lab in zip((" A", " B"), labels, strict=True)
                    )
                    prompts.append(
                        {
                            "id": q["id"] + "-" + str(rev),
                            "free_id": q["id"],
                            "panel": p,
                            "case": case,
                            "alternate": q["alternate"],
                            "kind": q["kind"],
                            "site": q["site"],
                            "order": rev,
                            "correct": int(q != opts[0]),
                            "question": text,
                            "ids": ids + suffix,
                        }
                    )
    assert len(prompts) == 576 and len({q["id"] for q in prompts}) == 576
    freeze(
        DESIGN,
        {
            "parent_sha256": sha(PARENT_DESIGN),
            "labels": [x[0] for x in labels],
            "rows": prompts,
            "protocol": "Secondary, constrained one-step measurement, locked before scoring any free runs. Present the original and alternative correct unevaluated equations for a given inventory, in both display orders and for both requested targets. Use same site, full 24 layers, forced identical assistant prefix. Compare the single next-token logits for ' A' and ' B'; count ties separately as incorrect. Record the full-vocabulary argmax as a coverage check. Primary descriptive contrast: fraction of stories selecting both intended equations under both display orders, versus both free numerical answers correct. This diagnostic supplies two candidate equations.",
        },
    )


def worker(s, a):
    import torch

    cfg = read(DESIGN)
    tag = sha(DESIGN)
    path = ROOT / "raw" / s / (a + ".json")
    if path.exists():
        return
    model, _ = load()
    state = source(a)
    digest = None
    if state:
        folder, name = state
        digest = install(model, name, folder)
    labels = cfg["labels"]
    out = {}
    with torch.inference_mode(), route(model, LAYOUTS[layout(a)], 24):
        for q in cfg["rows"]:
            if q["site"] != s:
                continue
            ids = torch.tensor([q["ids"]], device=model.device)
            logits = (
                model(input_ids=ids, use_cache=True, logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
            vals = logits[labels].tolist()
            mass = (logits[labels].logsumexp(0) - logits.logsumexp(0)).exp().item()
            out[q["id"]] = {
                "scores": vals,
                "top": int(logits.argmax().item()),
                "option_mass": mass,
            }
    save(
        path,
        {
            "arm": a,
            "site": s,
            "gpu": torch.cuda.get_device_name(),
            "design": tag,
            "sources": list(LAYOUTS[layout(a)]),
            "depth": 24,
            "checkpoint_sha256": digest,
            "predictions": out,
        },
    )


def score():
    from writer_equation_score import stratified
    from writer_kv23 import RUN

    cfg = read(DESIGN)
    tag = sha(DESIGN)
    assert (
        cfg["parent_sha256"] == sha(PARENT_DESIGN)
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    free = read(PARENT / "scores.json")
    totals = {p: {} for p in PANELS}
    detailed = {p: {} for p in PANELS}
    diffs = {}
    for a in ARMS:
        pred = {}
        for s in SITES:
            r = read(ROOT / "raw" / s / (a + ".json"))
            state = source(a)
            digest = (
                read(state[0] / (state[1] + "-train.json"))["checkpoint_sha256"]
                if state
                else None
            )
            assert (
                r["arm"],
                r["site"],
                r["design"],
                r["depth"],
                r["sources"],
                r["checkpoint_sha256"],
            ) == (a, s, tag, 24, list(LAYOUTS[layout(a)]), digest)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[s] in r["gpu"]
            assert set(r["predictions"]) == {
                q["id"] for q in cfg["rows"] if q["site"] == s
            }
            pred.update(r["predictions"])
        for p in PANELS:
            bits = {}
            paired = np.zeros((2, 2), dtype=int)
            items = np.zeros((2, 2), dtype=int)
            ties = covered = position_a = bothorders = 0
            option_mass = []
            rank = []
            breakdown = {}
            for kind in KINDS:
                outcomes = []
                detail = []
                for j in range(24):
                    case = f"{p}-{kind}-{j:02}"
                    case_score = []
                    case_free = []
                    by_order = []
                    for short in ("trigger", "other"):
                        key = case + "-" + short + "-direct"
                        by = []
                        for rev in (0, 1):
                            y = pred[key + "-" + str(rev)]
                            expected = int(short == "other") ^ rev
                            lo, hi = y["scores"]
                            m = (hi - lo) * (1 if expected else -1)
                            by.append(m > 0)
                            ties += lo == hi
                            covered += y["top"] in cfg["labels"]
                            option_mass.append(y["option_mass"])
                            position_a += lo > hi
                        by_order.append(by)
                        case_score.append(all(by))
                        bothorders += all(by)
                        case_free.append(free[p][a][key]["correct"])
                        items[int(case_free[-1]), int(case_score[-1])] += 1
                    success = all(case_score)
                    unassisted = all(case_free)
                    paired[int(unassisted), int(success)] += 1
                    outcomes.append(int(success))
                    bits[case] = {
                        "robust_choice": success,
                        "both_free": unassisted,
                        "choice_by_question_order": by_order,
                    }
                    detail.append(sum(case_score))
                rank.append(outcomes)
                breakdown[kind] = {
                    "four_choices": sum(outcomes),
                    "two_display_orders_per_question": sum(detail),
                }
            totals[p][a] = {
                "robust_stories": int(np.sum(rank)),
                "questions_robust_across_both_orders": bothorders,
                "free_by_choice_stories": paired.tolist(),
                "free_by_choice_questions": items.tolist(),
                "full_vocab_argmax_in_options": covered,
                "preferred_A": position_a,
                "mean_probability_either_option": float(np.mean(option_mass)),
                "ties": ties,
                "by_kind": breakdown,
            }
            detailed[p][a] = bits
            diffs[p, a] = np.array(rank)
    pairs = {}
    for p in PANELS:
        pairs[p] = {
            "verified_vs_W8": stratified(diffs[p, "verified"] - diffs[p, "W8"]),
            "select_vs_execute_avg": stratified(
                np.mean(
                    [
                        diffs[p, "select-" + o] - diffs[p, "execute-" + o]
                        for o in ("a", "b")
                    ],
                    axis=0,
                )
            ),
        }
    save(
        ROOT / "report.json",
        {
            "design_sha256": tag,
            "free_scores_sha256": sha(PARENT / "scores.json"),
            "predictions": len(cfg["rows"]) * len(ARMS),
            "totals": totals,
            "paired": pairs,
            "cases": detailed,
            "official_gate_open": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score", *SITES))
    p.add_argument("arm", choices=ARMS, nargs="?")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "score":
        score()
    else:
        worker(a.action, a.arm)
