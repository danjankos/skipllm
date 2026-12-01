"""Paired final-answer evaluation and verification of the matched protection-label study."""

import argparse
import hashlib
from collections import Counter
from fractions import Fraction
from itertools import combinations

import numpy as np

from answer_recovery import answer_key, checked_reading, jsonlines
from writer_followup import read, save
from writer_followup_score import extract, math_pair
from writer_kv23 import W8
from writer_kv23_score import blind_readings
from writer_protection import (
    ARMS,
    BANKS,
    COMPARATORS,
    DESIGN,
    OP,
    PARENT,
    PLAN,
    PROBE,
    ROOT,
    TRAINED,
    sha,
)


def raw(panel, arm, i):
    if panel == "previous" and arm in COMPARATORS:
        return (BANKS if arm == "gdn-only" else OP) / "fresh" / arm / f"{i}.json"
    if panel == "fit" and arm == "verified":
        return OP / "acquire" / arm / f"{i}.json"
    return ROOT / panel / arm / f"{i}.json"


def arms(panel):
    return ("verified", *TRAINED) if panel == "fit" else ARMS


def questions(panel):
    return (
        read(PROBE)["fit"]["questions"]
        if panel == "fit"
        else read(DESIGN)["panels"][panel]
    )


def samples(panel, partial=False):
    cfg = read(DESIGN)
    digests = {
        "W0": None,
        "gdn-only": cfg["gdn_sha256"],
        "verified": cfg["warm_sha256"],
    }
    for a in TRAINED:
        f = ROOT / (a + "-train.json")
        if f.exists():
            digests[a] = read(f)["checkpoint_sha256"]
    for q in questions(panel):
        i = q["id"]
        for a in arms(panel):
            f = raw(panel, a, i)
            if partial and not f.exists():
                continue
            r = read(f)
            if panel == "previous" and a == "gdn-only":
                assert r["bank_design_sha256"] == sha(BANKS / "design.json")
            else:
                assert r["checkpoint_sha256"] == digests[a]
            assert (r["arm"], r["id"], r["depth"], r["site"], tuple(r["sources"])) == (
                a,
                i,
                24,
                q["site"],
                () if a == "W0" else W8,
            )
            assert (
                {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                in r["gpu"]
                and 0 < r["steps"] <= 2048
                and (r["eos"] or r["steps"] == 2048)
            )
            if "span_token_ids" in r:
                ids = r["span_token_ids"]
                assert (
                    len(ids) == r["steps"] - int(r["eos"])
                    and r["generated_ids_sha256"]
                    == hashlib.sha256(str(ids).encode()).hexdigest()
                )
            yield q, r, answer_key(f"qwen-retention-train-{i}", r["text"])


def interval(left, right, ids):
    delta = np.array(
        [int(left[i]["correct"]) - int(right[i]["correct"]) for i in ids], dtype=np.int8
    )
    bootstrap = np.random.default_rng(27112903).choice(delta, (40000, len(ids))).mean(1)
    return np.quantile(bootstrap, [0.0125, 0.9875]).tolist()


def score(panel):
    qs = questions(panel)
    if any(not raw(panel, a, q["id"]).exists() for q in qs for a in arms(panel)):
        return False
    ids = [q["id"] for q in qs]
    gold = read(
        ROOT / "new-gold.json"
        if panel == "new"
        else OP / ("acquire-gold.json" if panel == "fit" else "fresh-gold.json")
    )
    rows = {a: {} for a in arms(panel)}
    blind = blind_readings()
    for q, r, key in samples(panel):
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        rows[r["arm"]][q["id"]] = {
            "key": key,
            "answer": v["answer"],
            "evidence": v["evidence"],
            "eos": r["eos"],
            "tokens": r["steps"] - int(r["eos"]),
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[str(q["id"])]),
        }
    if panel in ("previous", "fit"):
        archive = read(
            OP / (("acquire" if panel == "fit" else "fresh") + "-scores.json")
        )["rows"]
        for a in ("verified",) if panel == "fit" else ("verified", "W0"):
            assert all(
                all(
                    rows[a][i][k] == archive[a][str(i)][k]
                    for k in ("key", "correct", "answer", "eos", "tokens")
                )
                for i in ids
            )
        if panel == "previous":
            old = read(BANKS / "fresh-scores.json")["rows"]["gdn-only"]
            assert all(
                rows["gdn-only"][i]["correct"] == old[str(i)]["correct"]
                and rows["gdn-only"][i]["key"] == old[str(i)]["key"]
                for i in ids
            )
    retained = [i for i in ids if rows["verified"][i]["correct"]]
    wrong = [i for i in ids if not rows["verified"][i]["correct"]]
    segments = {"all": ids, "initially_correct": retained, "initially_wrong": wrong}
    if panel != "fit":
        for n in (False, True):
            for s in (False, True):
                segments[f"native={n},starting={s}"] = [
                    i
                    for i in ids
                    if rows["W0"][i]["correct"] == n
                    and rows["verified"][i]["correct"] == s
                ]
    counts = {
        k: {
            "n": len(group),
            "correct": {
                a: sum(d[i]["correct"] for i in group) for a, d in rows.items()
            },
        }
        for k, group in segments.items()
    }
    contrasts = [
        ("protected", "matched"),
        ("protected", "repair"),
        ("matched", "repair"),
        *((a, "verified") for a in rows if a != "verified"),
    ]
    pairs = {a + " vs " + b: math_pair(rows[a], rows[b], ids) for a, b in contrasts}
    primary = {}
    for label in ("all", "initially_correct"):
        group = segments[label]
        d = math_pair(rows["protected"], rows["matched"], group)
        d["simultaneous95"] = interval(rows["protected"], rows["matched"], group)
        primary[label] = d
    save(
        ROOT / (panel + "-scores.json"),
        {
            "panel": panel,
            "design_sha256": sha(DESIGN),
            "n": len(ids),
            "correct": counts["all"]["correct"],
            "strata": counts,
            "pairs": pairs,
            "primary": primary,
            "unresolved": {
                a: sum(r["answer"] is None for r in d.values()) for a, d in rows.items()
            },
            "truncated": {
                a: sum(not r["eos"] for r in d.values()) for a, d in rows.items()
            },
            "rows": rows,
        },
    )
    return True


def verified_packets(pattern):
    packets = list((PARENT.parent / "readings").glob(pattern))
    seen = set()
    for f in packets:
        source = {v["id"]: v["output"] for v in jsonlines(f)}
        out = jsonlines(f.with_name(f.name.replace("-input", "-output")))
        assert (
            not seen.intersection(source)
            and len(out) == len(source)
            and {v["id"] for v in out} == source.keys()
        )
        for v in out:
            checked_reading(v, source[v["id"]])
        seen.update(source)
    return len(packets), seen


def complete_answer_changes(rows, a, b):
    counts = Counter()
    for i, left in rows[a].items():
        right = rows[b][i]
        if left["correct"] == right["correct"]:
            continue
        direction = "gained" if left["correct"] else "lost"
        counts[direction] += 1
        if all(r["eos"] and r["answer"] is not None for r in (left, right)):
            counts[direction + "_both_numeric_eos"] += 1
    return counts


def audit():
    from writer_protection_probe import report

    cfg = read(DESIGN)
    plan = read(PLAN)
    spec = read(PROBE)
    assert sha(PLAN) == spec["plan_sha256"] and plan["design_sha256"] == sha(DESIGN)
    r = plan["rows"]
    groups = Counter(x["group"] for x in r)
    assert groups == {"recover": 27, "preserve": 14, "stable": 14}
    acq = read(OP / "acquire-scores.json")["rows"]
    source = {q["id"]: q["site"] for q in read(OP / "design.json")["panels"]["acquire"]}
    positives = {(x["id"], x["kind"]): x for x in r if x["group"] == "preserve"}
    stable = [x for x in r if x["group"] == "stable"]
    assert len({x["id"] for x in stable}) == len(stable) and not (
        {x["id"] for x in stable} & {x["id"] for x in r if x["group"] != "stable"}
    )
    for x in stable:
        y = positives[x["paired_id"], x["kind"]]
        i, j = str(x["id"]), str(y["id"])
        k = x["kind"]
        assert (
            source[x["id"]] == source[y["id"]]
            and acq["W0"][i]["correct"] == acq["W0"][j]["correct"]
        )
        assert (
            acq["verified"][i]["correct"]
            and acq["verified"][j]["correct"]
            and acq[k][i]["correct"]
            and not acq[k][j]["correct"]
        )
    training = {}
    text = {}
    for a in TRAINED:
        t = read(ROOT / (a + "-train.json"))
        summary = read(ROOT / (a + "-text.json"))
        assert (
            t["warm_sha256"] == cfg["warm_sha256"]
            and t["plan_sha256"] == sha(PLAN)
            and t["design_sha256"] == sha(DESIGN)
        )
        assert (
            t["initial_logits_exact"]
            and t["installed_final_logits_exact"]
            and t["checkpoint_sha256"] == sha(ROOT / (a + ".safetensors"))
        )
        assert (
            t["steps"] == 660
            and sum(t["scope"].values()) == 19005440
            and t["counts"]["math_ce_positions"] == (108 if a == "repair" else 164)
        )
        assert (
            summary["checkpoint_sha256"] == t["checkpoint_sha256"]
            and summary["audit"]["restored_own_logits_exact"]
            and summary["audit"]["cost_equal_to_w8"]
        )
        training[a] = {
            k: t[k] for k in ("counts", "gpu_seconds", "steps", "checkpoint_sha256")
        }
        text[a] = summary["summary"]
    assert (
        len({t["counts"]["kl_positions"] for t in training.values()})
        == len({t["counts"]["input_tokens"] for t in training.values()})
        == 1
    )
    panels = {p: read(ROOT / (p + "-scores.json")) for p in ("new", "previous", "fit")}
    assert all(
        not (set(panels[a]["rows"]["verified"]) & set(panels[b]["rows"]["verified"]))
        for a, b in combinations(panels, 2)
    )
    n_packets, seen = verified_packets("prtw*-input.jsonl")
    report()
    assert read(PARENT.parent / "component-gate.json")["open_test"] is False
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "plan_sha256": sha(PLAN),
            "training": training,
            "text": text,
            "primary": {p: v["primary"] for p, v in panels.items()},
            "correct": {p: v["correct"] for p, v in panels.items()},
            "final_numeric_agreement": {
                p: {
                    a: {
                        b: sum(
                            left["answer"] is not None
                            and v["rows"][b][i]["answer"] is not None
                            and Fraction(left["answer"])
                            == Fraction(v["rows"][b][i]["answer"])
                            for i, left in rows.items()
                        )
                        for b in ("verified", "W0")
                        if b in v["rows"]
                    }
                    for a, rows in v["rows"].items()
                }
                for p, v in panels.items()
            },
            "changes_with_complete_answers": {
                p: {
                    b: complete_answer_changes(v["rows"], "protected", b)
                    for b in ("matched", "verified", "repair")
                }
                for p, v in panels.items()
            },
            "raw_new_generations": sum(
                len(list((ROOT / p).glob("*/*.json"))) for p in panels
            ),
            "blind_readings": len(seen),
            "blind_packets": n_packets,
            "probe_sha256": sha(ROOT / "probe-scores.json"),
            "official_gate_open": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("new", "previous", "fit", "audit"))
    a = p.parse_args().action
    if a == "audit":
        audit()
    elif not score(a):
        p.exit(1, "still waiting for complete generations or blind readings\n")
