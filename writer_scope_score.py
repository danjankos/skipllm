"""Evaluate transaction counterfactuals and retention with question-level pairing."""

from collections import Counter
from fractions import Fraction

import numpy as np

from answer_recovery import answer_key, extract
from writer_followup import read, save
from writer_kv23 import RUN, W8
from writer_kv23_score import blind_readings
from writer_label_score import final_clock
from writer_protection_score import verified_packets
from writer_scope_training import (
    ARMS,
    DESIGN,
    LEARNED,
    LOSSES,
    ORDERS,
    PANELS,
    PLAN,
    ROOT,
    source,
)
from writer_task_policy import sha

RAW = ROOT / "raw"
PREFIX = {
    "binding": "scope-counterfactual-",
    "svamp": "svamp-",
    "gsm-repeat": "qwen-retention-train-",
    "earlier": "tqcontrast-",
}


def samples(partial=False):
    yield from generation_samples(DESIGN, RAW, ARMS, source, PREFIX, partial)


def generation_samples(design, raw, arms, weight_source, prefix, partial, *, layouts=None, panels=None):
    cfg = read(design)
    tag = sha(design)
    digests = {}
    for a in arms:
        checkpoint = weight_source(a)
        if checkpoint is None:
            digests[a] = None
            continue
        d, n = checkpoint
        f = d / (n + "-train.json")
        if f.exists():
            digests[a] = read(f)["checkpoint_sha256"]
    for panel, qs in cfg["panels"].items():
        if panels is not None and panel not in panels:
            continue
        for q in qs:
            for a in arms:
                path = raw / panel / a / (str(q["id"]) + ".json")
                if partial and not path.exists():
                    continue
                r = read(path)
                assert (
                    r["id"],
                    r["arm"],
                    r["site"],
                    r["panel"],
                    r["depth"],
                    tuple(r["sources"]),
                    r["design_sha256"],
                    r["checkpoint_sha256"],
                ) == (
                    q["id"],
                    a,
                    q["site"],
                    panel,
                    24,
                    layouts[a] if layouts is not None else (() if a == "W0" else W8),
                    tag,
                    digests[a],
                )
                assert (
                    {"local": "4090", "diamond": "MI250", "x570": "9700"}[q["site"]]
                    in r["gpu"]
                    and 0 < r["steps"] <= 2048
                    and (r["steps"] == 2048 or r["eos"])
                )
                yield q, r, answer_key(prefix[panel] + str(q["id"]), r["text"])


def interval(d):
    d = np.array(d, dtype=float)
    rng = np.random.default_rng(27113015)
    vals = np.concatenate(
        [rng.choice(d, (1000, len(d)), replace=True).mean(axis=1) for _ in range(20)]
    )
    return {
        "delta": float(d.mean()),
        "ci95": np.quantile(vals, [0.025, 0.975]).tolist(),
        "n": len(d),
    }


def summarize(rows, cfg, gold):
    nums = {}
    states = {}
    units = {}
    cases = [i for i in cfg["cases"] if i.startswith("test")]
    for a in ARMS:
        d = rows["binding"][a]
        nums[a] = {}
        states[a] = {}
        for task in ("net", "count"):
            pair = {
                i: all(d[f"{i}-{role}-{task}"]["correct"] for role in ("one", "rest"))
                for i in cases
            }
            states[a][task] = pair
            same_number = 0
            opposite_correct = Counter()
            for case in cases:
                answers = {}
                for role, other in (("one", "rest"), ("rest", "one")):
                    s = d[f"{case}-{role}-{task}"]["answer"]
                    answers[role] = Fraction(s) if s is not None else None
                    opposite_correct[role] += answers[role] == Fraction(
                        gold["binding"][f"{case}-{other}-{task}"]
                    )
                same_number += (
                    answers["one"] is not None and answers["one"] == answers["rest"]
                )
            nums[a][task] = {
                "both": sum(pair.values()),
                "same_final_number_in_both_versions": same_number,
                "answer_matches_opposite_version": dict(opposite_correct),
                "one": sum(d[f"{i}-one-{task}"]["correct"] for i in cases),
                "rest": sum(d[f"{i}-rest-{task}"]["correct"] for i in cases),
                "both_by_wording": {
                    str(form): sum(
                        v for i, v in pair.items() if cfg["cases"][i]["form"] == form
                    )
                    for form in range(4)
                },
            }
        for p in ("svamp", "gsm-repeat", "earlier"):
            states[a][p] = {i: v["correct"] for i, v in rows[p][a].items()}
            nums[a][p] = sum(states[a][p].values())
        joint = Counter()
        for i in cases:
            for role in ("one", "rest"):
                count = int(d[f"{i}-{role}-count"]["correct"])
                net = int(d[f"{i}-{role}-net"]["correct"])
                joint[f"count{count}_net{net}"] += 1
        nums[a]["same_case_two_separate_questions"] = dict(joint)
        nums[a]["unresolved"] = {
            p: sum(v["answer"] is None for v in rows[p][a].values()) for p in PANELS
        }
        nums[a]["truncated"] = {
            p: sum(not v["eos"] for v in rows[p][a].values()) for p in PANELS
        }
        nums[a]["mean_generated_steps"] = {
            p: sum(v["steps"] for v in rows[p][a].values()) / len(rows[p][a])
            for p in PANELS
        }
        nums[a]["outputs_with_training_declarations"] = {
            p: sum(v["has_training_declaration"] for v in rows[p][a].values())
            for p in PANELS
        }
    order_pairs = {}
    averages = {}
    retention = {}
    for metric in ("net", "count", "svamp", "gsm-repeat", "earlier"):
        unit = list(states["verified"][metric])
        units[metric] = len(unit)

        bits = {
            arm: np.array([states[arm][metric][i] for i in unit], dtype=int)
            for arm in ARMS
        }
        retention[metric] = {}
        for native, warm in ((1, 1), (1, 0), (0, 1), (0, 0)):
            selected = (bits["W0"] == native) & (bits["verified"] == warm)
            retention[metric][f"native{native}_warm{warm}"] = {
                "total": int(selected.sum()),
                "correct": {a: int(bits[a][selected].sum()) for a in LEARNED},
            }

        for left, right in (
            ("sold", "bought"),
            ("sold", "solution"),
            ("bought", "solution"),
            *((loss, "verified") for loss in LOSSES),
        ):
            key = f"{left} vs {right}"
            deltas = []
            for order in ORDERS:
                l = left + "-" + order
                r = right if right == "verified" else right + "-" + order
                delta = bits[l] - bits[r]
                deltas.append(delta)
                order_pairs.setdefault(metric, {}).setdefault(key, {})[order] = {
                    "gains": int((delta > 0).sum()),
                    "losses": int((delta < 0).sum()),
                }
            averages.setdefault(metric, {})[key] = interval(np.mean(deltas, axis=0))
    return {
        "counts": nums,
        "units": units,
        "paired_by_order": order_pairs,
        "average_over_orders": averages,
        "by_native_and_warm_correctness": retention,
        "previous_regressions_in_gsm_repeat": {
            i: {a: rows["gsm-repeat"][a][i] for a in ARMS}
            for i in ("3909", "3426", "6043")
            if i in rows["gsm-repeat"]["verified"]
        },
    }


def audit(cfg, rows, gold):
    import ast

    from transformers import AutoTokenizer

    from writer_action_study import OLD
    from writer_label_replication import ROOT as PRIOR
    from writer_placement import MODEL, chat_ids
    from writer_protection_transfer import SOURCE, SPEC, number, template
    from writer_self_counts import ROOT as SELF
    from writer_target_quantity import ROOT as TX

    assert (
        sha(SELF / "report.json") == cfg["parent_report"]
        and sha(PLAN) == cfg["plan_sha256"]
        and sha(ROOT / "gold.json") == cfg["gold_sha256"]
    )
    assert (
        sha(SOURCE) == cfg["source_svamp"]
        and read(RUN / "component-gate.json")["open_test"] is False
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    qs = cfg["panels"]
    expect = {"binding": 192, "svamp": 256, "gsm-repeat": 128, "earlier": 24}
    for p, n in expect.items():
        assert n == len(qs[p]) == len(gold[p]) and all(
            set(x) == set(gold[p]) for x in rows[p].values()
        )
        assert all(q["ids"] == chat_ids(tok, q["question"]) for q in qs[p])
    tests = {k: v for k, v in cfg["cases"].items() if k.startswith("test")}
    trains = {k: v for k, v in cfg["cases"].items() if k.startswith("train")}
    assert (
        len(trains) == 96
        and len(tests) == 48
        and len({tuple(v["numbers"]) for v in cfg["cases"].values()}) == 144
    )
    assert not {v["domain"] for v in tests.values()} & {
        v["domain"] for v in trains.values()
    }
    for i, v in tests.items():
        groups, stacks, items, price, sale = v["numbers"]
        capacity = stacks * items
        for role, n in (("one", 1), ("rest", groups - 1)):
            assert Fraction(gold["binding"][f"{i}-{role}-count"]) == n * capacity
            assert (
                Fraction(gold["binding"][f"{i}-{role}-net"])
                == groups * capacity * price - n * capacity * sale
            )
        assert len({q["site"] for q in qs["binding"] if q["case"] == i}) == 1
    originals = {r["ID"]: r for r in read(SOURCE)}
    old = {template(originals[q["id"]]["Body"]) for q in read(SPEC)["questions"]}
    new = []
    for q in qs["svamp"]:
        r = originals[q["id"]]
        new.append(template(r["Body"]))
        assert q["question"] == r["Body"].strip() + " " + r["Question"].strip()
        assert (
            Fraction(gold["svamp"][q["id"]])
            == number(ast.parse(r["Equation"].strip(), mode="eval").body)
            == Fraction(str(r["Answer"]))
        )
    assert len(set(new)) == 256 and not set(new) & old
    plan = read(PLAN)
    assert plan["archive_sha256"] == sha(OLD / "train.json")
    checks = {}
    for order in ORDERS:
        x = plan["orders"][order]
        for offset in (0, 384):
            target = sorted(j for t, j in x[offset : offset + 384] if t == "target")
            assert target == list(range(192))
    assert (
        Counter(map(tuple, plan["orders"]["a"]))
        == Counter(map(tuple, plan["orders"]["b"]))
        and plan["orders"]["a"] != plan["orders"]["b"]
    )
    for r in plan["rows"]:
        groups, stacks, items, price, sale = trains[r["case"]]["numbers"]
        h = 1 if r["role"] == "one" else groups - 1
        assert tok.decode([r["ids"][r["positions"]["sold"] + 1]]) == str(
            h
        ) and tok.decode([r["ids"][r["positions"]["bought"] + 1]]) == str(groups)
        assert set(r["common"]) == set(range(r["first"], len(r["ids"]) - 1)) - set(
            r["positions"].values()
        )
        sol = tok.decode(r["ids"][r["first"] + 1 : -1])
        assert sol.endswith("#### " + str(stacks * items * (groups * price - h * sale)))
    expected = 2 * sum(len(r["common"]) for r in plan["rows"])
    for a in LEARNED:
        m = read(ROOT / (a + "-train.json"))
        c = m["counts"]
        assert (
            sha(ROOT / (a + ".safetensors")) == m["checkpoint_sha256"]
            and m["warm_sha256"] == cfg["warm"]
            and m["design_sha256"] == sha(DESIGN)
            and m["plan_sha256"] == sha(PLAN)
        )
        assert (
            m["steps"] == 768
            and sum(m["scope"].values()) == 19005440
            and m["initial_logits_exact"]
            and m["installed_final_logits_exact"]
        )
        assert (
            c["answer_ce_positions"] == expected
            and c["math_ce_positions"] == (0 if a.startswith("solution") else 384)
            and c["kl_positions"] == 24576
        )
        checks[a] = {
            k: m[k] for k in ("steps", "counts", "checkpoint_sha256", "gpu_seconds")
        }
    assert len({v["counts"]["input_tokens"] for v in checks.values()}) == 1
    replay = {}
    for p, folder, old_panel in (
        ("earlier", TX, "contrast"),
        ("gsm-repeat", PRIOR, "eval"),
    ):
        replay[p] = {}
        for a in ("W0", "verified"):
            n = 0
            for q in qs[p]:
                f = str(q["id"]) + ".json"
                x = read(RAW / p / a / f)
                y = read(folder / "raw" / old_panel / a / f)
                assert (
                    x["gpu"] == y["gpu"]
                    and x["checkpoint_sha256"] == y["checkpoint_sha256"]
                )
                n += x["generated_ids_sha256"] == y["generated_ids_sha256"]
            replay[p][a] = n
    return checks, replay


def score():
    cfg = read(DESIGN)
    gold = read(ROOT / "gold.json")
    total = len(ARMS) * sum(len(x) for x in cfg["panels"].values())
    if len(list(RAW.glob("*/*/*.json"))) != total:
        return False
    blind = blind_readings()
    rows = {p: {a: {} for a in ARMS} for p in PANELS}
    for q, r, key in samples():
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        p = r["panel"]
        i = str(q["id"])
        ans = final_clock(q["question"], r["text"]) or v["answer"]
        rows[p][r["arm"]][i] = {
            "answer": ans,
            "correct": ans is not None and Fraction(ans) == Fraction(gold[p][i]),
            "key": key,
            "evidence": v["evidence"],
            "eos": r["eos"],
            "steps": r["steps"],
            "has_training_declaration": any(
                tag in r["text"].casefold()
                for tag in ("groups sold:", "groups purchased:")
            ),
        }
    checks, replay = audit(cfg, rows, gold)
    summary = summarize(rows, cfg, gold)
    packets, keys = verified_packets("scopetrain*-input.jsonl")
    assert keys.issubset(
        {
            v["key"]
            for models in rows.values()
            for d in models.values()
            for v in d.values()
            if v["key"] in blind
        }
    )
    save(ROOT / "scores.json", rows)
    save(
        ROOT / "report.json",
        {
            "design_sha256": sha(DESIGN),
            "scores_sha256": sha(ROOT / "scores.json"),
            "generations": total,
            "training": checks,
            "baseline_token_replay": replay,
            **summary,
            "new_blind_answers": len(keys),
            "new_blind_packets": packets,
            "official_gate_open": False,
        },
    )
    return True


if __name__ == "__main__" and not score():
    raise SystemExit("Waiting for model answers or blind readings")
