"""Audit self-fed item counts and paired final answers without oracle inputs."""

from collections import Counter
from fractions import Fraction

from answer_recovery import extract
from writer_followup import read, save
from writer_kv23 import RUN
from writer_kv23_score import blind_readings
from writer_protection_score import verified_packets
from writer_quantity_history import ROOT as HISTORY
from writer_quantity_ledger import MAIN, PROBE
from writer_self_counts import ARMS, DESIGN, LEDGER, ROOT, samples
from writer_task_policy import sha


def score():
    cfg = read(DESIGN)
    old = read(PROBE)
    assert (
        cfg["ledger_report"] == sha(LEDGER / "report.json")
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    if len(list((ROOT / "raw").glob("*/*.json"))) != 936:
        return False
    oracle_questions = {
        x["id"]: x["question"] for x in read(LEDGER / "design.json")["rows"]
    }
    base = read(MAIN / "scores.json")
    base.update(read(HISTORY / "scores.json")["contrast"])
    controls = read(LEDGER / "scores.json")
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    for q, r, key in samples():
        a = r["arm"]
        i = q["transaction"]
        step = q["step"]
        entry = rows[a].setdefault(i, {"steps": {}})
        entry["steps"][step] = r["steps"]
        if step != "net":
            continue
        found = blind.get(key) or extract(r)
        if found is None:
            return False
        f = old["transactions"][i]
        sold = f["per_group"] * f["units"]
        counts = r["predicted_counts"]
        fallback = any(n is None for n in counts.values())
        ok_b = counts["bought"] == sold * f["groups"]
        ok_s = counts["sold"] == sold
        ref = HISTORY if a in ("W8", "uniform") else MAIN
        oldfile = ref / "raw/contrast" / a / (i + "-net.json")
        before = read(oldfile)
        assert (
            before["gpu"] == r["gpu"]
            and before["checkpoint_sha256"] == r["checkpoint_sha256"]
        )
        replay = None
        if fallback:
            matched = before
            assert r["question"] == next(
                c["original"] for c in cfg["cases"] if c["id"] == i
            )
            replay = r["generated_ids_sha256"] == matched["generated_ids_sha256"]
        elif ok_b and ok_s:
            matched = read(LEDGER / "raw/ledger" / a / (i + "-net-units.json"))
            assert (
                oracle_questions[i + "-net-units"] == r["question"]
                and matched["gpu"] == r["gpu"]
                and matched["checkpoint_sha256"] == r["checkpoint_sha256"]
            )
            replay = r["generated_ids_sha256"] == matched["generated_ids_sha256"]
        value = found["answer"]
        entry.update(
            key=key,
            answer=value,
            evidence=found["evidence"],
            correct=value is not None and Fraction(value) == f["net"][0],
            counts=counts,
            bought_correct=ok_b,
            sold_correct=ok_s,
            fallback=fallback,
            direct=base[a][i + "-net"]["category"] == "net",
            neutral=controls[a][i + "-net-neutral"]["correct"],
            oracle=controls[a][i + "-net-units"]["correct"],
            direct_steps=before["steps"],
            matched_prompt_token_replay=replay,
            eos=r["eos"],
        )
    packets, blind_keys = verified_packets("tqself*-input.jsonl")
    assert blind_keys == {
        r["key"] for d in rows.values() for r in d.values() if r["key"] in blind
    }
    metrics = {}
    for a, d in rows.items():
        assert len(d) == 24 and all(len(v["steps"]) == 3 for v in d.values())
        splits = Counter()
        split_correct = Counter()
        for v in d.values():
            category = (
                "fallback"
                if v["fallback"]
                else {
                    (True, True): "both",
                    (True, False): "bought_only",
                    (False, True): "sold_only",
                    (False, False): "neither",
                }[v["bought_correct"], v["sold_correct"]]
            )
            splits[category] += 1
            split_correct[category] += v["correct"]
        metrics[a] = {
            k: sum(v[k] for v in d.values())
            for k in (
                "correct",
                "direct",
                "oracle",
                "neutral",
                "fallback",
                "bought_correct",
                "sold_correct",
            )
        }
        metrics[a].update(
            gains=[i for i, v in d.items() if v["correct"] and not v["direct"]],
            losses=[i for i, v in d.items() if v["direct"] and not v["correct"]],
            correct_by_counts=dict(split_correct),
            count_groups=dict(splits),
            identical_inputs=sum(
                v["matched_prompt_token_replay"] is not None for v in d.values()
            ),
            identical_outputs=sum(
                v["matched_prompt_token_replay"] is True for v in d.values()
            ),
            all_generated_steps=sum(sum(v["steps"].values()) for v in d.values()),
            direct_steps=sum(v["direct_steps"] for v in d.values()),
        )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "generations": 936,
            "metrics": metrics,
            "blind_packets": packets,
            "blind_answers": len(blind_keys),
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__" and not score():
    raise SystemExit("Waiting for generations or blind readings")
