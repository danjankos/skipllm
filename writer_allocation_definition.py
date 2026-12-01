"""Test whether explicitly defining a delivery-list allocation changes W8's final amounts."""

import argparse
from fractions import Fraction

from writer_amount_training import DESIGN as MAIN_DESIGN
from writer_amount_training import ROOT as MAIN
from writer_amount_training import TEST, source
from writer_followup import read, save
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = MAIN / "allocation-definition"
DESIGN = ROOT / "design.json"


def prepare():
    from transformers import AutoTokenizer

    cfg = read(MAIN_DESIGN)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = []
    for q in cfg["panels"]["transactions"]:
        if q["task"] not in ("proceeds", "net"):
            continue
        plural = TEST[cfg["cases"][q["case"]]["domain"]][1]
        assert (
            plural.endswith("s") and q["question"].count(" On the delivery list,") == 1
        )
        for label, sentence in (
            (
                "reminder",
                "Each allocation has its own entry on the delivery list for the original order.",
            ),
            (
                "definition",
                f"Each allocation includes all the goods set aside for one {plural[:-1]}.",
            ),
        ):
            txt = q["question"].replace(
                " On the delivery list,", " " + sentence + " On the delivery list,"
            )
            rows.append(
                {
                    **q,
                    "base_id": q["id"],
                    "id": q["id"] + "-" + label,
                    "condition": label,
                    "question": txt,
                    "ids": chat_ids(tok, txt),
                }
            )
    assert len({q["question"] for q in rows}) == 384
    freeze(
        DESIGN,
        {
            "panels": {"probe": rows},
            "main_design": sha(MAIN_DESIGN),
            "gold_sha256": sha(MAIN / "gold.json"),
            "protocol": "Post hoc diagnostic motivated by the warm W8 medal answer that equated a starred allocation with one item. Use all 48 inventories and both scope variants, same untrained warm W8, hardware, full 24-layer greedy 2048 protocol and original frozen numeric labels. For proceeds and net only, insert one sentence before the starred-list sentence. Explicit mapping from allocation to the whole share for one receiving group vs a reminder of separate list entries; keep the original unmodified run as the third condition. No item count, dollar amount, or arithmetic supplied. Compare paired final net answers within transaction, sale proceeds secondary, and isolate answers numerically matching one resold item or original payment minus one unit's sale price. No model selection or official test.",
        },
    )


def worker(site):
    cfg = read(DESIGN)
    generate_arm(
        site,
        "verified",
        ("probe",),
        ROOT,
        sha(DESIGN),
        source("verified"),
        get_questions=cfg["panels"].__getitem__,
    )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(
        DESIGN,
        ROOT / "raw",
        ("verified",),
        source,
        {"probe": "allocation-def-"},
        partial,
    )


def score():
    import numpy as np

    from answer_recovery import extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval

    if (
        len(list((ROOT / "raw/probe/verified").glob("*.json"))) != 384
        or not (MAIN / "report.json").exists()
    ):
        return False
    cfg = read(DESIGN)
    main = read(MAIN_DESIGN)
    gold = read(MAIN / "gold.json")["transactions"]
    scores = read(MAIN / "scores.json")["transactions"]["verified"]
    assert (
        cfg["main_design"] == sha(MAIN_DESIGN)
        and cfg["gold_sha256"] == sha(MAIN / "gold.json")
        and read(MAIN / "report.json")["scores_sha256"] == sha(MAIN / "scores.json")
        and read(MAIN / "report.json")["official_gate_open"] is False
    )
    base = {q["id"]: q for q in main["panels"]["transactions"]}
    blind = blind_readings()
    rows = {"original": {}, "reminder": {}, "definition": {}}
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        i = q["base_id"]
        other = read(MAIN / "raw/transactions/verified" / (i + ".json"))
        assert all(
            r[f] == other[f]
            for f in ("arm", "gpu", "site", "checkpoint_sha256", "sources", "depth")
        )
        rows["original"][i] = scores[i]
        x = v["answer"]
        rows[q["condition"]][i] = {
            "answer": x,
            "correct": x is not None and Fraction(x) == Fraction(gold[i]),
            "evidence": v["evidence"],
            "key": k,
            "steps": r["steps"],
            "eos": r["eos"],
        }
    counts = {}
    paired = {}
    cases = [c for c in main["cases"] if c.startswith("dev")]
    for task in ("net", "proceeds"):
        counts[task] = {}
        paired[task] = {}
        bits = {}
        for label, ds in rows.items():
            bits[label] = np.array(
                [
                    [
                        int(ds[f"{c}-{role}-{task}"]["correct"])
                        for role in ("marked", "other")
                    ]
                    for c in cases
                ]
            )
            wrong_one = []
            for i, d in ds.items():
                q = base[i]
                if q["task"] != task:
                    continue
                g, c, u, p, s = main["cases"][q["case"]]["numbers"]
                hyp = s if task == "proceeds" else g * c * u * p - s
                if d["answer"] is not None and Fraction(d["answer"]) == hyp:
                    wrong_one.append(i)
            counts[task][label] = {
                "correct": int(bits[label].sum()),
                "both": int(np.all(bits[label], axis=1).sum()),
                "one_item_value": wrong_one,
                "single_group": int(
                    bits[label][[not main["cases"][c]["multi"] for c in cases]].sum()
                ),
                "multiple_groups": int(
                    bits[label][[main["cases"][c]["multi"] for c in cases]].sum()
                ),
            }
        for left, right in (
            ("definition", "reminder"),
            ("definition", "original"),
            ("reminder", "original"),
        ):
            delta = bits[left] - bits[right]
            paired[task][left + " vs " + right] = {
                **interval(delta.mean(axis=1)),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
            }
    pk, keys = verified_packets("amunit*-input.jsonl")
    assert keys.issubset(
        {
            d["key"]
            for label in ("reminder", "definition")
            for d in rows[label].values()
            if d["key"] in blind
        }
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "generations": 384,
            "reused_originals": 192,
            "counts": counts,
            "paired": paired,
            "design_sha256": sha(DESIGN),
            "main_report": sha(MAIN / "report.json"),
            "scores_sha256": sha(ROOT / "scores.json"),
            "blind_answers": len(keys),
            "blind_packets": pk,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score", "local", "diamond", "x570"))
    p.add_argument("slot", nargs="?", type=int, default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "score":
        if not score():
            raise SystemExit("Awaiting answers or main report")
    else:
        worker(args.action)
