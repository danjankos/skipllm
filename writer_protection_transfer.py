"""Evaluate original SVAMP pairs sharing a narrative template, with inference paired by family."""

import argparse
import ast
import hashlib
import operator
import random
import re
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np

from answer_recovery import answer_key
from writer_followup import generate, read, save
from writer_kv23 import W8
from writer_placement import MODEL, chat_ids, load
from writer_protection import ARMS, DESIGN, ROOT, TRAINED, claim, configure
from writer_task_policy import freeze, sha

FOLDER = ROOT / "svamp"
SPEC = FOLDER / "design.json"
SOURCE = FOLDER / "source" / "SVAMP.json"
REV = "78e727689e1c1bebfc4be39c446898e8e10b0518"


def template(s):
    return " ".join(re.sub(r"\d+(?:[.,]\d+)*", " # ", s.casefold()).split())


def number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if not isinstance(node, ast.BinOp):
        raise TypeError("Unexpected published equation syntax")
    op = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }[type(node.op)]
    return op(number(node.left), number(node.right))


def prepare():
    from transformers import AutoTokenizer

    collection = read(SOURCE)
    assert (
        sha(SOURCE)
        == "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
    )
    assert len(collection) == len({x["ID"] for x in collection}) == 1000
    groups = defaultdict(list)
    invalid = []
    for r in collection:
        if number(ast.parse(r["Equation"].strip(), mode="eval").body) != Fraction(
            str(r["Answer"])
        ):
            invalid.append(r["ID"])
            continue
        groups[template(r["Body"])].append(r)
    rng = random.Random(27112904)
    pairs = []
    for t in sorted(groups):
        eligible = [
            (a, b)
            for a, b in combinations(sorted(groups[t], key=lambda r: r["ID"]), 2)
            if template(a["Question"]) != template(b["Question"])
            and a["Answer"] != b["Answer"]
        ]
        if eligible:
            pairs.append((t, *rng.choice(eligible)))
    rng.shuffle(pairs)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    qs = []
    gold = {}
    meta = []
    for j, (t, a, b) in enumerate(pairs):
        slot = j * 13 % 32
        site = "local" if slot < 16 else "diamond" if slot < 31 else "x570"
        meta.append(
            {
                "family": j,
                "body_template_sha256": hashlib.sha256(t.encode()).hexdigest(),
                "items": [a["ID"], b["ID"]],
            }
        )
        for r in (a, b):
            text = r["Body"].strip() + " " + r["Question"].strip()
            i = r["ID"]
            qs.append(
                {
                    "id": i,
                    "question": text,
                    "ids": chat_ids(tok, text),
                    "site": site,
                    "family": j,
                    "type": r["Type"].replace("Divison", "Division"),
                }
            )
            gold[i] = str(Fraction(str(r["Answer"])))
    freeze(FOLDER / "gold.json", gold)
    freeze(
        SPEC,
        {
            "source": "https://github.com/arkilpatel/SVAMP/blob/" + REV + "/SVAMP.json",
            "source_sha256": sha(SOURCE),
            "license": "source/LICENSE",
            "parent_sha256": sha(DESIGN),
            "seed": 27112904,
            "protocol": "Secondary transfer assessment locked before study accuracy was scored. All narrative families with at least two unmodified items whose body texts match after replacing digit strings and normalizing whitespace/case, whose requested-question templates differ, and whose numeric answers differ. Exclude published equation/answer mismatches before forming families. Uniform seeded selection of one pair per eligible family; same hardware per family. Evaluate numeric accuracy by item and both-right accuracy by family, including families with either or both predictions wrong. 2048-token maximum, same math prompt as GSM8K, no training on SVAMP. Cluster bootstrap by family for item accuracy.",
            "invalid_equation_answer": invalid,
            "families": meta,
            "questions": qs,
        },
    )


def worker(site, slot):
    cfg = read(DESIGN)
    spec = read(SPEC)
    digest = sha(SPEC)
    model, tok = load()
    # Each arm transition reloads the complete set of Writer weights. Run native on the untouched model.
    order = ARMS[slot:] + ARMS[:slot]
    for a in order:
        if a == "W0" and a != order[0]:
            del model
            model, tok = load()
        ck = configure(model, a, cfg)
        for q in spec["questions"]:
            if q["site"] != site:
                continue
            f = FOLDER / "raw" / a / (q["id"] + ".json")
            if f.exists():
                continue
            with claim(f) as own:
                if own:
                    r = generate(
                        model, tok, q, "W0" if a == "W0" else "W8", max_new_tokens=2048
                    )
                    save(
                        f,
                        {
                            **r,
                            "site": site,
                            "arm": a,
                            "checkpoint_sha256": ck,
                            "design_sha256": digest,
                        },
                    )


def samples(partial):
    cfg = read(DESIGN)
    spec = read(SPEC)
    digest = sha(SPEC)
    weights = {
        "W0": None,
        "gdn-only": cfg["gdn_sha256"],
        "verified": cfg["warm_sha256"],
        **{a: read(ROOT / (a + "-train.json"))["checkpoint_sha256"] for a in TRAINED},
    }
    for q in spec["questions"]:
        for a in ARMS:
            f = FOLDER / "raw" / a / (q["id"] + ".json")
            if partial and not f.exists():
                continue
            r = read(f)
            assert (
                r["id"],
                r["arm"],
                r["site"],
                r["design_sha256"],
                r["checkpoint_sha256"],
            ) == (q["id"], a, q["site"], digest, weights[a])
            assert r["depth"] == 24 and tuple(r["sources"]) == (() if a == "W0" else W8)
            assert (
                {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                in r["gpu"]
                and 0 < r["steps"] <= 2048
                and (r["eos"] or r["steps"] == 2048)
            )
            yield q, r, answer_key("svamp-" + q["id"], r["text"])


def score():
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    spec = read(SPEC)
    pairs = [x["items"] for x in spec["families"]]
    qs = spec["questions"]
    ids = [q["id"] for q in qs]
    gold = read(FOLDER / "gold.json")
    assert len(set(ids)) == len(ids) == 2 * len(pairs)
    rows = {a: {} for a in ARMS}
    blind = blind_readings()
    for q, r, key in samples(False):
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        rows[r["arm"]][q["id"]] = {
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[q["id"]]),
            "answer": v["answer"],
            "evidence": v["evidence"],
            "key": key,
            "eos": r["eos"],
        }
    family = {
        a: {
            j: {"correct": all(d[i]["correct"] for i in pair)}
            for j, pair in enumerate(pairs)
        }
        for a, d in rows.items()
    }
    summary = {}
    for a, b in [
        ("protected", "matched"),
        ("protected", "repair"),
        *((a, "verified") for a in ARMS if a != "verified"),
    ]:
        delta = np.array(
            [
                sum(
                    int(rows[a][i]["correct"]) - int(rows[b][i]["correct"])
                    for i in pair
                )
                / 2
                for pair in pairs
            ]
        )
        boot = (
            np.random.default_rng(27112905).choice(delta, (30000, len(pairs))).mean(1)
        )
        d = math_pair(rows[a], rows[b], ids)
        item = {
            k: v
            for k, v in d.items()
            if k in ("n", "left_correct", "right_correct", "wins", "losses", "delta")
        }
        summary[a + " vs " + b] = {
            "items": {
                **item,
                "family_cluster95": np.quantile(boot, [0.025, 0.975]).tolist(),
            },
            "families": math_pair(family[a], family[b]),
        }
    save(
        FOLDER / "scores.json",
        {
            "design_sha256": sha(SPEC),
            "n_items": len(ids),
            "n_families": len(pairs),
            "items_correct": {
                a: sum(v["correct"] for v in d.values()) for a, d in rows.items()
            },
            "both_correct": {
                a: sum(v["correct"] for v in d.values()) for a, d in family.items()
            },
            "contrasts": summary,
            "unresolved": {
                a: sum(v["answer"] is None for v in d.values()) for a, d in rows.items()
            },
            "rows": rows,
        },
    )
    return True


def audit():
    from writer_protection_score import complete_answer_changes, verified_packets

    source = {r["ID"]: r for r in read(SOURCE)}
    spec = read(SPEC)
    gold = read(FOLDER / "gold.json")
    d = read(FOLDER / "scores.json")
    assert sha(SOURCE) == spec["source_sha256"] and sha(SPEC) == d["design_sha256"]
    assert spec["parent_sha256"] == sha(DESIGN)
    by_id = {q["id"]: q for q in spec["questions"]}
    for pair in spec["families"]:
        a, b = (by_id[i] for i in pair["items"])
        assert a["family"] == b["family"] == pair["family"] and a["site"] == b["site"]
        x, y = (source[q["id"]] for q in (a, b))
        assert template(x["Body"]) == template(y["Body"])
        assert (
            template(x["Question"]) != template(y["Question"])
            and gold[x["ID"]] != gold[y["ID"]]
        )
        for q, r in ((a, x), (b, y)):
            assert q["question"] == r["Body"].strip() + " " + r["Question"].strip()
            assert Fraction(gold[q["id"]]) == number(
                ast.parse(r["Equation"].strip(), mode="eval").body
            )
    packets, seen = verified_packets("svpr*-input.jsonl")
    assert all(set(rows) == by_id.keys() for rows in d["rows"].values())
    prior = read(ROOT / "report.json")
    generations = len(list((FOLDER / "raw").glob("*/*.json")))
    assert generations == len(by_id) * len(ARMS)
    save(
        ROOT / "combined-report.json",
        {
            "gsm_sha256": sha(ROOT / "report.json"),
            "transfer_sha256": sha(FOLDER / "scores.json"),
            "gsm_correct": prior["correct"],
            "transfer_items": d["items_correct"],
            "transfer_families": d["both_correct"],
            "transfer_changes_with_complete_answers": {
                b: complete_answer_changes(d["rows"], "protected", b)
                for b in ("verified", "matched", "repair")
            },
            "transfer_blind_packets": packets,
            "transfer_blind_readings": len(seen),
            "new_generations_across_studies": prior["raw_new_generations"]
            + generations,
            "official_gate_open": prior["official_gate_open"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("prepare", "score", "audit", "local", "diamond", "x570")
    )
    p.add_argument("slot", nargs="?", type=int, default=0, choices=range(len(ARMS)))
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "audit":
        audit()
    elif a.action == "score":
        if not score():
            p.exit(1, "waiting for blind answer extraction\n")
    else:
        worker(a.action, a.slot)
