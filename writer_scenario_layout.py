"""Compare full-depth Qwen Writer placements under crossed numbers and question targets."""

import argparse
import ast
import operator
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product

from writer_followup import FAMILY, LAYOUTS, read, route, save
from writer_kv23 import RUN
from writer_label_replication import weights
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_protection_transfer import SOURCE, SPEC, template
from writer_scope_training import site
from writer_task_policy import freeze, sha

ROOT = RUN / "scenario-layouts"
DESIGN = ROOT / "design.json"
GOLD = ROOT / "gold.json"
ARMS = ("W0", *FAMILY, "verified")
NUM = re.compile(r"\d+(?:[.,]\d+)*")
OP = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
APPLY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
# Recorded from the two source narratives and questions, before any inference.
FLAGS = {
    "chal-44": "birds and storks can overlap",
    "chal-517": "birds and storks can overlap",
    "chal-15": "birds and storks can overlap",
    "chal-459": "overlap between camping periods",
    "chal-413": "overlap between camping periods",
    "chal-78": "brought versus bought at park",
    "chal-103": "brought versus bought at park",
    "chal-65": "more pastries sold than baked",
    "chal-368": "students may propose multiple foods",
    "chal-450": "chocolate and candy can overlap",
    "chal-666": "purchase exceeds available money or unclear comparison",
    "chal-19": "implied negative starting stock",
    "chal-26": "implied negative starting stock",
    "chal-623": "asks for approximate total",
    "chal-122": "cakes versus cookies",
    "chal-360": "implied negative peaches",
    "chal-175": "implied negative peaches",
    "chal-509": "participants may repeat across days",
    "chal-493": "implausibly long harvest",
    "chal-512": "crayons versus all supplies",
    "chal-287": "removed more crayons than held",
    "chal-335": "unclear comparative reference",
    "chal-690": "used more blocks than held",
    "chal-489": "gum and candy can overlap",
    "chal-80": "profit versus sale proceeds",
    "chal-797": "movies watched exceed available set",
    "chal-334": "discarded more roses than held",
    "chal-12": "tables versus sets of tables",
    "chal-359": "birds leaving exceed residents",
    "chal-46": "implied negative crunches",
}


def slots(row):
    numbers = [Fraction(n.replace(",", "")) for n in NUM.findall(row["Body"])]
    if not numbers or len(set(numbers)) != len(numbers) or NUM.search(row["Question"]):
        raise ValueError("Non-unique operands or numeric question")

    def parse(node):
        if isinstance(node, ast.Constant):
            return numbers.index(Fraction(str(node.value)))
        op = OP[type(node.op)]
        a, b = parse(node.left), parse(node.right)
        if op in "+*" and str(a) > str(b):
            a, b = b, a
        return (op, a, b)

    return numbers, parse(ast.parse(row["Equation"].strip(), mode="eval").body)


def evaluate(expr, numbers):
    if isinstance(expr, int):
        return numbers[expr]
    op, a, b = expr
    value = APPLY[op](evaluate(a, numbers), evaluate(b, numbers))
    if value <= 0 or value.denominator != 1:
        raise ValueError("Invalid intermediate count")
    return value


def candidates(records):
    families = defaultdict(list)
    for row in records:
        try:
            nums, expr = slots(row)
            if evaluate(expr, nums) == Fraction(str(row["Answer"])):
                families[template(row["Body"])].append((row, nums, expr))
        except (ValueError, KeyError, ZeroDivisionError, AttributeError):
            continue
    pools = defaultdict(list)
    for family, rows in families.items():
        for a, b in combinations(rows, 2):
            if (
                a[2] == b[2]
                or a[0]["Question"].casefold().strip()
                == b[0]["Question"].casefold().strip()
            ):
                continue
            try:
                values = {evaluate(y[2], x[1]) for x, y in product((a, b), repeat=2)}
            except (ValueError, ZeroDivisionError):
                continue
            if len(values) == 4:
                pools[family].append((a[0], b[0]))
    return pools


def source(arm):
    return weights("verified") if arm == "verified" else None


def layout(arm):
    return "W8" if arm == "verified" else arm


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    records = read(SOURCE)
    assert sha(SOURCE) == read(SPEC)["source_sha256"]
    pools = candidates(records)
    assert (len(pools), sum(map(len, pools.values()))) == (93, 173)
    rng = random.Random(27113040)
    questions, gold, meta = [], {}, []
    published = {
        " ".join((r["Body"] + " " + r["Question"]).lower().split()) for r in records
    }
    for j, t in enumerate(sorted(pools)):
        ab = rng.choice(
            sorted(pools[t], key=lambda pair: (pair[0]["ID"], pair[1]["ID"]))
        )
        values = [slots(row) for row in ab]
        meta.append(
            {
                "family": j,
                "anchors": [row["ID"] for row in ab],
                "template": t,
                "flag": FLAGS.get(ab[0]["ID"]),
                "symbolic": [str(x[1]) for x in values],
            }
        )
        for b, q in product(range(2), repeat=2):
            text = ab[b]["Body"].strip() + " " + ab[q]["Question"].strip()
            i = f"f{j:02}-b{b}q{q}"
            gold[i] = str(evaluate(values[q][1], values[b][0]))
            questions.append(
                {
                    "id": i,
                    "family": j,
                    "body": b,
                    "ask": q,
                    "site": site(j),
                    "body_id": ab[b]["ID"],
                    "ask_id": ab[q]["ID"],
                    "in_public_source": " ".join(text.lower().split()) in published,
                    "question": text,
                    "ids": chat_ids(tok, text),
                }
            )
            if b == q:
                assert Fraction(gold[i]) == Fraction(str(ab[b]["Answer"]))
    assert len({q["question"] for q in questions}) == 372
    assert sum(bool(m["flag"]) for m in meta) == len(FLAGS)
    freeze(GOLD, gold)
    freeze(
        DESIGN,
        {
            "source_sha256": sha(SOURCE),
            "gold_sha256": sha(GOLD),
            "seed": 27113040,
            "warm_sha256": read(
                source("verified")[0] / (source("verified")[1] + "-train.json")
            )["checkpoint_sha256"],
            "arms": {a: list(LAYOUTS[layout(a)]) for a in ARMS},
            "families": meta,
            "panels": {"grid": questions},
            "primary": "Unadapted W8 versus unadapted W2, all four final numbers correct per narrative family. Paired bootstrap over 93 families. Two body number assignments and two target questions, including the two published diagonal items, with four distinct answer keys. All seven arms for a family run on the same type of GPU with the full 24 layers, greedy to EOS or 2048. Fixed deepest source 20 for all migrated layouts. Also report the two published, two crossed and full-source matches; repeat excluding pre-flagged cases. Native and adapted W8 are separate references. Development assessment on a previously used corpus; no confirmation-set access.",
        },
    )


def worker(site_name, slot):
    panels = read(DESIGN)["panels"]
    pivot = slot % len(ARMS)
    for a in ARMS[pivot:] + ARMS[:pivot]:
        generate_arm(
            site_name,
            a,
            ("grid",),
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=panels.__getitem__,
            layout=layout(a),
        )


def samples(partial=False):
    from writer_scope_score import generation_samples

    yield from generation_samples(
        DESIGN,
        ROOT / "raw",
        ARMS,
        source,
        {"grid": "svgrid-"},
        partial,
        layouts={a: LAYOUTS[layout(a)] for a in ARMS},
    )


def measure():
    import torch

    from writer_placement import load, step_cost
    from writer_task_policy import install

    model, _ = load()
    q = read(DESIGN)["panels"]["grid"][0]
    assert len(q["ids"]) >= 41
    ids = torch.tensor([q["ids"]], device=model.device)
    costs = {}
    with torch.inference_mode():
        for a in ARMS:
            if source(a):
                bank, name = source(a)
                assert install(model, name, bank) == read(DESIGN)["warm_sha256"]
            with route(model, LAYOUTS[layout(a)], 24):
                costs[a] = step_cost(model, ids)
    assert all(costs[a] == costs["W2"] for a in (*FAMILY, "verified"))
    save(
        ROOT / "costs.json",
        {
            "design_sha256": sha(DESIGN),
            "id": q["id"],
            "gpu": torch.cuda.get_device_name(),
            "costs": costs,
        },
    )


def score():
    from answer_recovery import extract
    from writer_kv23_score import blind_readings
    from writer_protection_score import verified_packets
    from writer_scope_score import interval

    if (
        len(list((ROOT / "raw").glob("*/*/*.json"))) != 2604
        or not (ROOT / "costs.json").exists()
    ):
        return False
    cfg = read(DESIGN)
    assert sha(SOURCE) == cfg["source_sha256"] and sha(GOLD) == cfg["gold_sha256"]
    assert read(ROOT / "costs.json")["design_sha256"] == sha(DESIGN)
    assert read(RUN / "component-gate.json")["open_test"] is False
    gold = read(GOLD)
    questions = cfg["panels"]["grid"]
    collection = {r["ID"]: r for r in read(SOURCE)}
    earlier_questions = {q["question"] for q in read(SPEC)["questions"]}
    overlap = Counter()
    for q in questions:
        body, ask = collection[q["body_id"]], collection[q["ask_id"]]
        assert q["question"] == body["Body"].strip() + " " + ask["Question"].strip()
        assert template(body["Body"]) == template(ask["Body"])
        assert Fraction(gold[q["id"]]) == evaluate(slots(ask)[1], slots(body)[0])
        assert q["site"] == site(q["family"])
        if q["question"] in earlier_questions:
            overlap["original" if q["body"] == q["ask"] else "crossed"] += 1
    assert all(cfg["arms"][a] == list(LAYOUTS[layout(a)]) for a in ARMS)
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    used = set()
    for q, r, k in samples():
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        if k in blind:
            used.add(k)
        answer = v["answer"]
        rows[r["arm"]][q["id"]] = {
            "correct": answer is not None
            and Fraction(answer) == Fraction(gold[q["id"]]),
            "answer": answer,
            "key": k,
            "steps": r["steps"],
            "eos": r["eos"],
            "evidence": v["evidence"],
        }
    n_packets, keys = verified_packets("svgrid*-input.jsonl")
    assert keys == used
    measures = {}
    groups = {
        "all": [x["family"] for x in cfg["families"]],
        "unflagged": [x["family"] for x in cfg["families"] if x["flag"] is None],
    }
    totals = {g: {} for g in groups}
    for a in ARMS:
        measures[a] = {}
        for j in groups["all"]:
            c = [
                int(rows[a][f"f{j:02}-b{b}q{q}"]["correct"])
                for b, q in product(range(2), repeat=2)
            ]
            measures[a][j] = {
                "all_four": int(all(c)),
                "either_wrong": int(not all(c)),
                "original_both": c[0] * c[3],
                "crossed_both": c[1] * c[2],
                "original_items": c[0] + c[3],
                "crossed_items": c[1] + c[2],
                "all_items": sum(c),
                "same_numbers_both_asks": c[0] * c[1] + c[2] * c[3],
                "same_ask_both_numbers": c[0] * c[2] + c[1] * c[3],
            }
        for g, families in groups.items():
            totals[g][a] = {
                k: sum(measures[a][j][k] for j in families) for k in measures[a][0]
            }
    paired = {}
    for left, right in (
        ("W8", "W2"),
        ("W7", "W2"),
        ("W9", "W2"),
        ("W10", "W2"),
        ("W7", "W9"),
        ("W7", "W10"),
        ("W10", "W9"),
        ("W8", "W0"),
        ("W2", "W0"),
        ("verified", "W8"),
    ):
        pair = {}
        for group, fam in groups.items():
            d = [
                measures[left][j]["all_four"] - measures[right][j]["all_four"]
                for j in fam
            ]
            pair[group] = {
                **interval(d),
                "gains": [j for j, v in zip(fam, d) if v > 0],
                "losses": [j for j, v in zip(fam, d) if v < 0],
            }
        paired[left + " vs " + right] = pair
    confusions = {}
    native_pairing = {}
    for a in ARMS:
        errors = Counter()
        native = Counter()
        for q in cfg["panels"]["grid"]:
            ident = q["id"]
            j, b, target = q["family"], q["body"], q["ask"]
            raw = rows[a][ident]
            native_correct = rows["W0"][ident]["correct"]
            native[f"native{int(native_correct)}_arm{int(raw['correct'])}"] += 1
            if raw["correct"]:
                continue
            possible = {
                Fraction(
                    gold[f"f{j:02}-b{b}q{1 - target}"]
                ): "same_numbers_other_question",
                Fraction(
                    gold[f"f{j:02}-b{1 - b}q{target}"]
                ): "other_numbers_same_question",
                Fraction(
                    gold[f"f{j:02}-b{1 - b}q{1 - target}"]
                ): "other_numbers_other_question",
            }
            ans = raw["answer"]
            errors[
                possible.get(Fraction(ans), "other_number")
                if ans is not None
                else "no_answer"
            ] += 1
        confusions[a] = dict(errors)
        native_pairing[a] = dict(native)
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "costs_sha256": sha(ROOT / "costs.json"),
            "generations": 2604,
            "blind_packets": n_packets,
            "blind_answers": len(keys),
            "sizes": {k: len(v) for k, v in groups.items()},
            "exact_prompt_overlap_with_svamp396": dict(overlap),
            "crossed_in_source": sum(
                q["in_public_source"]
                for q in cfg["panels"]["grid"]
                if q["body"] != q["ask"]
            ),
            "totals": totals,
            "paired": paired,
            "by_family": measures,
            "wrong_answer_matches": confusions,
            "item_retention": native_pairing,
            "truncated": {
                a: sum(not v["eos"] for v in ds.values()) for a, ds in rows.items()
            },
            "no_answer": {
                a: sum(v["answer"] is None for v in ds.values())
                for a, ds in rows.items()
            },
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("prepare", "measure", "score", "local", "diamond", "x570")
    )
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "measure":
        measure()
    elif a.action == "score":
        if not score():
            raise SystemExit("Awaiting outputs, cost accounting or blind review")
    else:
        worker(a.action, a.slot)
