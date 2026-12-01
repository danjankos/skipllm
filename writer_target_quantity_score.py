"""Score independent gross/net probes with numeric and blinded expression extraction."""

from collections import Counter
from fractions import Fraction

from answer_recovery import answer_key
from writer_followup import read, save
from writer_followup_score import extract
from writer_kv23 import RUN, W8
from writer_kv23_score import blind_readings
from writer_label_replication import weights
from writer_protection_score import verified_packets
from writer_target_quantity import ARMS, ASK, DESIGN, PREVIOUS, ROOT
from writer_task_policy import sha

RAW = ROOT / "raw/contrast"


def samples(partial=False):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    digests = {"W0": None}
    for arm in ARMS[1:]:
        folder, label = weights(arm)
        digests[arm] = read(folder / (label + "-train.json"))["checkpoint_sha256"]
    for q in cfg["rows"]:
        for a in ARMS:
            f = RAW / a / (q["id"] + ".json")
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["arm"],
                r["id"],
                r["site"],
                r["depth"],
                r["panel"],
                r["checkpoint_sha256"],
                r["design_sha256"],
            ) == (a, q["id"], q["site"], 24, "contrast", digests[a], tag)
            assert tuple(r["sources"]) == (() if a == "W0" else W8)
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield q, r, answer_key("tqcontrast-" + q["id"], r["text"])


def category(fact, value):
    if value is None:
        return "unresolved"
    n = Fraction(value)
    if n == fact["gross"]:
        return "gross"
    if n in fact["net"]:
        return "net"
    if n in fact["proceeds"]:
        return "proceeds"
    return "other"


def measure(transactions, rows):
    transfer = [k for k, v in transactions.items() if v["panel"] == "transfer"]
    metrics = {}
    pair = {}
    source = {}
    for a, d in rows.items():
        both = {
            k
            for k in transfer
            if all(d[k + "-" + t]["category"] == t for t in ("gross", "net"))
        }
        pair[a] = both
        counts = {
            t: dict(Counter(d[k + "-" + t]["category"] for k in transfer)) for t in ASK
        }
        metrics[a] = {
            "both": len(both),
            "both_ids": sorted(both),
            "counts": counts,
            "both_by_wording": [
                sum(transactions[k]["wording"] == j for k in both) for j in (0, 1)
            ],
            "unresolved": sum(v["answer"] is None for v in d.values()),
            "truncated": sum(not v["eos"] for v in d.values()),
        }
        source[a] = {
            k: {t: d[k + "-" + t]["answer"] for t in ASK}
            for k in transactions
            if k not in transfer
        }
    for a in rows:
        metrics[a]["pair_gains_vs_warm"] = sorted(pair[a] - pair["verified"])
        metrics[a]["pair_losses_vs_warm"] = sorted(pair["verified"] - pair[a])
        changes = Counter(
            (
                rows["verified"][k + "-open"]["category"],
                rows[a][k + "-open"]["category"],
            )
            for k in transfer
        )
        metrics[a]["open_vs_warm"] = {
            w + " to " + m: n for (w, m), n in sorted(changes.items())
        }
    return metrics, source


def score():
    cfg = read(DESIGN)
    assert (
        cfg["previous_report"] == sha(PREVIOUS / "report.json")
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    facts = cfg["transactions"]
    assert (
        len(facts) == 27 and set(cfg["arms"]) == set(ARMS) and len(cfg["rows"]) == 108
    )
    for f in facts.values():
        if f["panel"] == "transfer":
            items = f["per_group"] * f["units"]
            receipts = f["sale"] * items
            bill = f["price"] * items * f["groups"]
            assert (f["gross"], f["net"], f["proceeds"]) == (
                bill,
                [bill - receipts],
                [receipts],
            )
    if len(list(RAW.glob("*/*.json"))) != 2160:
        return False
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    replays = {}
    for q, r, key in samples():
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        a = r["arm"]
        rows[a][q["id"]] = {
            "key": key,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "category": category(facts[q["transaction"]], v["answer"]),
            "eos": r["eos"],
            "steps": r["steps"],
        }
        if q["id"] == "source-ambiguous-open":
            before = read(PREVIOUS / "raw/eval" / a / "3909.json")
            assert (
                before["gpu"] == r["gpu"]
                and before["checkpoint_sha256"] == r["checkpoint_sha256"]
            )
            replays[a] = {
                "tokens_equal": before["generated_ids_sha256"]
                == r["generated_ids_sha256"],
                "current": r["generated_ids_sha256"],
                "previous": before["generated_ids_sha256"],
            }
    metrics, source = measure(facts, rows)
    packets, keys = verified_packets("tqcontrast*-input.jsonl")
    used = {r["key"] for d in rows.values() for r in d.values() if r["key"] in blind}
    assert keys == used and all(len(v) == 108 for v in rows.values())
    for a in ARMS[1:]:
        folder, label = weights(a)
        assert (
            sha(folder / (label + ".safetensors"))
            == read(folder / (label + "-train.json"))["checkpoint_sha256"]
        )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "generations": 2160,
            "transfer_transactions": 24,
            "anchor_variants": 3,
            "metrics": metrics,
            "source": source,
            "source_replay": replays,
            "blind_packets": packets,
            "blind_answers": len(keys),
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    if not score():
        raise SystemExit("Waiting for complete generations or blind readings")
