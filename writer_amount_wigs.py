"""Check the recovered wig answer against the previously frozen unit-price and lot-price prompts."""

import argparse

from writer_amount_training import ARMS, LEARNED, source
from writer_amount_training import ROOT as MAIN
from writer_followup import read, save
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = MAIN / "wig-replay"
DESIGN = ROOT / "design.json"


def prepare():
    from writer_target_quantity import ROOT as PREVIOUS

    old = read(PREVIOUS / "design.json")
    qs = [q for q in old["rows"] if q["id"].startswith("source-")]
    assert len(qs) == 12 and {q["site"] for q in qs} == {"diamond"}
    freeze(
        DESIGN,
        {
            "panels": {"source": qs},
            "parent_report": sha(MAIN / "report.json"),
            "previous_design": sha(PREVIOUS / "design.json"),
            "previous_scores": sha(PREVIOUS / "scores.json"),
            "protocol": "Post hoc after both three-target checkpoints reproduced the archived 110 on GSM8K train problem 3909. Reuse all 12 earlier prompts for this one story. Ask purchase, resale, net, and original open question for original price phrasing, explicitly per wig, explicitly whole lot. No new training. Report all final answers; amounts for the explicit price and target are determined, while the open question can reasonably refer to gross or net. Verify full generated-token replay of original against the completed main study on the identical GPU class.",
        },
    )


def worker(slot):
    qs = read(DESIGN)["panels"]
    n = slot % len(LEARNED)
    for a in LEARNED[n:] + LEARNED[:n]:
        generate_arm(
            "diamond",
            a,
            ("source",),
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=qs.__getitem__,
        )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(
        DESIGN, ROOT / "raw", LEARNED, source, {"source": "tqcontrast-"}, partial
    )


def score():
    from fractions import Fraction

    from answer_recovery import answer_key, extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_target_quantity import ROOT as PREVIOUS

    if len(list((ROOT / "raw/source").glob("*/*.json"))) != 48:
        return False
    cfg = read(DESIGN)
    prior = read(PREVIOUS / "scores.json")
    blind = blind_readings()
    assert (
        cfg["parent_report"] == sha(MAIN / "report.json")
        and cfg["previous_scores"] == sha(PREVIOUS / "scores.json")
        and cfg["previous_design"] == sha(PREVIOUS / "design.json")
        and read(MAIN / "report.json")["official_gate_open"] is False
    )
    rows = {a: {} for a in ARMS}
    for q in cfg["panels"]["source"]:
        for a in ARMS[:2]:
            i = q["id"]
            d = prior[a][i]
            r = read(PREVIOUS / "raw/contrast" / a / (i + ".json"))
            assert (
                d["key"] == answer_key("tqcontrast-" + i, r["text"])
                and r["site"] == "diamond"
                and r["depth"] == 24
            )
            rows[a][i] = d
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        rows[r["arm"]][q["id"]] = {
            "key": k,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "eos": r["eos"],
            "steps": r["steps"],
        }
    replay = {}
    correct = {}
    for a, ds in rows.items():
        exact = "source-ambiguous-open.json"
        path = PREVIOUS / "raw/contrast" if a in ARMS[:2] else ROOT / "raw/source"
        x = read(path / a / exact)
        y = read(MAIN / "raw/gsm" / a / "3909.json")
        assert (x["gpu"], x["checkpoint_sha256"]) == (y["gpu"], y["checkpoint_sha256"])
        replay[a] = x["generated_ids_sha256"] == y["generated_ids_sha256"]
        correct[a] = {}
        for price, proceeds in (("each", 40), ("lot", 4)):
            for task, amount in (
                ("gross", 150),
                ("proceeds", proceeds),
                ("net", 150 - proceeds),
            ):
                s = ds[f"source-{price}-{task}"]["answer"]
                correct[a][price + "-" + task] = s is not None and Fraction(s) == amount
    pk, keys = verified_packets("amwig*-input.jsonl")
    assert keys.issubset(
        {v["key"] for a in LEARNED for v in rows[a].values() if v["key"] in blind}
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "new_generations": 48,
            "reused_controls": 24,
            "scores_sha256": sha(ROOT / "scores.json"),
            "design_sha256": sha(DESIGN),
            "original_exact_replays": replay,
            "explicit_price_and_target": correct,
            "answers": {
                a: {i: v["answer"] for i, v in ds.items()} for a, ds in rows.items()
            },
            "blind_answers": len(keys),
            "blind_packets": pk,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "score", "diamond"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare()
    elif a.mode == "score":
        if not score():
            raise SystemExit("Awaiting answers")
    else:
        worker(a.slot)
