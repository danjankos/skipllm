"""Verify the all-question intervention study, bank decomposition, and blind numeric extraction."""

from collections import Counter
from itertools import combinations

from transformers import AutoTokenizer

from answer_recovery import checked_reading, jsonlines
from writer_action_later import token_category
from writer_followup import read, save
from writer_followup_score import math_pair
from writer_onpolicy import DESIGN, KINDS, PANELS, PARENT, ROOT, basefile
from writer_onpolicy_banks import FOLDER, SPEC
from writer_onpolicy_score import GATE, act
from writer_placement import MODEL
from writer_retention_dev import normalized
from writer_task_policy import sha


def audit():
    cfg = read(DESIGN)
    ck = cfg["weights"]
    assert sha(PARENT / "verified.safetensors") == ck
    assert not read(PARENT.parent / "component-gate.json")["open_test"]
    text_sets = [
        {normalized(q["question"]) for q in qs} for qs in cfg["panels"].values()
    ]
    assert all(len(s) == 384 for s in text_sets)
    assert all(not a & b for a, b in combinations(text_sets, 2))
    reader = PARENT.parent / "readings"
    seen = set()
    packets = list(reader.glob("opw*-input.jsonl"))
    for f in packets:
        inputs = {r["id"]: r["output"] for r in jsonlines(f)}
        outputs = jsonlines(f.with_name(f.name.replace("-input", "-output")))
        assert len(inputs) == len(outputs) and set(inputs) == {r["id"] for r in outputs}
        assert not (seen & inputs.keys())
        seen.update(inputs)
        for r in outputs:
            checked_reading(r, inputs[r["id"]])
    gate = read(GATE)
    assert gate["rule"] == max(
        gate["curve"], key=lambda r: (r["correct"], -r["actions"])
    )
    assert gate["design_sha256"] == sha(DESIGN)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    category = token_category(tok)
    results = {}
    for p in PANELS:
        res = read(ROOT / (p + "-scores.json"))
        assert res["design_sha256"] == sha(DESIGN) and res["gate_sha256"] == sha(GATE)
        assert p == "acquire" or not res["actionable_labels"]
        types = {}
        source = Counter()
        improved = Counter()
        agreement_labels = {k: Counter() for k in KINDS}
        fired = 0
        rows = res["rows"]
        for q in cfg["panels"][p]:
            i = str(q["id"])
            source[q["site"]] += 1
            base = rows["verified"][i]
            ar = rows["arithmetic"][i]
            selected = read(ROOT / p / "selection" / (i + ".json"))
            on = act(ar, gate["rule"]["threshold"])
            fired += on
            assert rows["gate"][i] == (ar if on else base)
            for kind in KINDS:
                pt = selected["items"][kind]
                if pt is None:
                    assert rows[kind][i] == base
                    continue
                r = rows[kind][i]
                tag = kind + "/" + category(pt["warm"]) + "->" + category(pt["teacher"])
                c = types.setdefault(tag, Counter())
                c["available"] += 1
                if r["correct"] != base["correct"]:
                    change = "rescued" if r["correct"] else "harmed"
                    c[change] += 1
                    agreement = rows["W0"][i]["correct"] == base["correct"]
                    agreement_labels[kind][
                        ("agreed_" if agreement else "disagreed_") + change
                    ] += 1
                    if (
                        r["answer"] is not None
                        and base["answer"] is not None
                        and r["eos"]
                        and base["eos"]
                    ):
                        c[change + "_both_numeric_eos"] += 1
                    improved[kind] += 1
        assert fired == res["gate_actions"] and sum(source.values()) == res["n"] == 384
        assert all(
            res["available"][k]
            == sum(
                c["available"] for tag, c in types.items() if tag.startswith(k + "/")
            )
            for k in KINDS
        )
        if p == "acquire":
            labels = res["actionable_labels"]
            assert (
                len(labels)
                == sum(improved.values())
                == len({(l["id"], l["kind"]) for l in labels})
            )
            for l in labels:
                pt = read(ROOT / p / "selection" / f"{l['id']}.json")["items"][
                    l["kind"]
                ]
                tokens = read(basefile(p, "verified", l["id"]))["span_token_ids"]
                assert tokens[l["at"]] == pt["warm"]
                assert (
                    l["at"] == pt["at"]
                    and l["winner"]
                    == pt["teacher" if l["direction"] == "recover" else "warm"]
                )
        results[p] = {
            "n": res["n"],
            "correct": res["correct"],
            "hardware_questions": dict(source),
            "positions": types,
            "labels_by_original_outcome_agreement": agreement_labels,
            "gate_actions": fired,
            "actionable_train_labels": len(res["actionable_labels"]),
            "scores_sha256": sha(ROOT / (p + "-scores.json")),
        }
    banks = {}
    checks = {}
    for site in ("local", "diamond", "x570"):
        for arm in ("uniform", "gdn-only", "kv-only"):
            entry = read(FOLDER / "audit" / f"{site}-{arm}.json")
            assert (
                entry["spec_sha256"] == sha(SPEC)
                and entry["site"] == site
                and entry["arm"] == arm
            )
            assert entry["restored_full_logits"] and entry["fields"] == [48] * 5
            checks[f"{site}-{arm}"] = entry["cost"]
    for p in ("fresh", "previous"):
        d = read(FOLDER / (p + "-scores.json"))
        native = read(ROOT / (p + "-scores.json"))["rows"]["W0"]
        assert d["correct"]["verified"] == results[p]["correct"]["verified"] and d[
            "spec_sha256"
        ] == sha(SPEC)
        banks[p] = {
            "correct": d["correct"],
            "factorial_interaction": d["interaction"],
            "relative_to_native": {
                a: math_pair(rows, native) for a, rows in d["rows"].items()
            },
            "scores_sha256": sha(FOLDER / (p + "-scores.json")),
        }
    save(
        ROOT / "report.json",
        {
            "full_depth": 24,
            "weights": ck,
            "gate": gate["rule"],
            "panels": results,
            "banks": banks,
            "full_depth_cost_and_cache_audit": checks,
            "blind_packets": len(packets),
            "blind_generations": len(seen),
            "official_gate_open": False,
        },
    )
    print({p: d["correct"] for p, d in results.items()}, banks, flush=True)


if __name__ == "__main__":
    audit()
