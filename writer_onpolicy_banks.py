"""Decompose the learned Writer update by bank using free math generation at full depth."""

import argparse
import os
from fractions import Fraction

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from answer_recovery import answer_key
from writer_action_study import OLD, claim
from writer_alignment import WriterWeights
from writer_followup import generate, read, save
from writer_kv23 import W8
from writer_onpolicy import DESIGN, PARENT, ROOT, basefile
from writer_placement import load
from writer_task_policy import freeze, sha

FOLDER = ROOT / "banks"
SPEC = FOLDER / "design.json"
HYBRID = ("gdn-only", "kv-only")
ARMS = ("uniform", *HYBRID, "verified")
PANELS = ("previous", "fresh")
FILES = (OLD / "uniform.safetensors", PARENT / "verified.safetensors")


def group(key):
    return "kv-only" if key.startswith("weights.23_") else "gdn-only"


def prepare():
    old, new = (load_file(str(p)) for p in FILES)
    expected = {
        f"weights.{i}_in_proj_{s}" for i in (21, 22) for s in ("qkv", "a", "b")
    } | {"weights.23_k_proj", "weights.23_v_proj"}
    assert old.keys() == new.keys() == expected
    updates = {}
    for k, v in old.items():
        assert new[k].dtype == v.dtype == torch.bfloat16 and new[k].shape == v.shape
        updates[k] = {
            "elements": v.numel(),
            "changed": int((v != new[k]).sum()),
            "update_l2": float((new[k].float() - v.float()).norm()),
        }
    freeze(
        SPEC,
        {
            "panel_design_sha256": sha(DESIGN),
            "weights_sha256": [sha(p) for p in FILES],
            "updates": updates,
            "panels": list(PANELS),
            "primary": "384 fresh all questions. Prespecified factorial accuracy interaction (both - GDN-only - KV-only + neither), question-paired bootstrap. Previous 384 secondary. No training or checkpoint selection. Identical W8 routing, prompt, device, greedy protocol. Only substitute the new checkpoint's learned group of rows into the common warm checkpoint. No outcomes from fresh used to choose these groups.",
        },
    )


def selected_weights(arm, spec):
    states = [load_file(str(p)) for p in FILES]
    assert [sha(p) for p in FILES] == spec["weights_sha256"]
    return {k: states[int(group(k) == arm)][k] for k in states[0]}


def export_group(arm):
    spec = read(SPEC)
    selected = selected_weights(arm, spec)
    path = FOLDER / (arm + ".safetensors")
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            save_file(selected, str(tmp))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    restored = load_file(str(path))
    assert restored.keys() == selected.keys() and all(
        torch.equal(v, restored[k]) for k, v in selected.items()
    )
    freeze(
        FOLDER / (arm + "-train.json"),
        {
            "arm": arm,
            "checkpoint_sha256": sha(path),
            "spec_sha256": sha(SPEC),
            "parents": spec["weights_sha256"],
            "assembly_optimizer_steps": 0,
            "updated_group": arm,
            "other_group": "warm uniform",
        },
    )


def install_group(model, arm, spec):
    selected = selected_weights(arm, spec)
    writer = WriterWeights(model.model.language_model.layers, (21, 22, 23))
    writer.load_state_dict(selected)
    writer.install()
    for key, (proj, start) in writer.projections.items():
        assert torch.equal(
            proj.weight[start:].detach().cpu(), selected["weights." + key]
        )


def raw(panel, arm, i):
    if arm == "verified":
        return basefile(panel, arm, i)
    if arm == "uniform" and panel == "previous":
        return PARENT / "dev" / arm / f"{i}.json"
    return FOLDER / panel / arm / f"{i}.json"


def worker(site, order):
    from writer_followup import route
    from writer_placement import step_cost
    from writer_ridge_audit import check_restoration

    cfg, spec = read(DESIGN), read(SPEC)
    digest = sha(SPEC)
    model, tok = load()
    ids = next(q["ids"] for q in cfg["panels"]["acquire"] if len(q["ids"]) >= 44)
    sequence = torch.tensor([ids[:44]], device=model.device)
    with torch.inference_mode(), route(model, W8, 24):
        baseline_cost = step_cost(model, sequence)
    for arm in order:
        install_group(model, arm, spec)
        audit = FOLDER / "audit" / f"{site}-{arm}.json"
        with claim(audit) as own:
            if own:
                depths = [20, 24, 21, 22, 24]
                pieces = [sequence[:, :40], *sequence[:, 40:].split(1, dim=1)]
                fields = check_restoration(model, pieces, depths)
                with torch.inference_mode(), route(model, W8, 24):
                    cost = step_cost(model, sequence)
                assert cost == baseline_cost
                save(
                    audit,
                    {
                        "site": site,
                        "arm": arm,
                        "depths": depths,
                        "fields": fields,
                        "restored_full_logits": True,
                        "cost": cost,
                        "spec_sha256": digest,
                    },
                )
        for panel in PANELS:
            if arm == "uniform" and panel == "previous":
                continue
            for q in cfg["panels"][panel]:
                if q["site"] != site:
                    continue
                f = raw(panel, arm, q["id"])
                if f.exists():
                    continue
                with claim(f) as own:
                    if own:
                        r = generate(model, tok, q, "W8", max_new_tokens=2048)
                        save(
                            f,
                            {
                                **r,
                                "arm": arm,
                                "site": site,
                                "bank_design_sha256": digest,
                            },
                        )


def samples(panel, partial=False):
    cfg, spec = read(DESIGN), read(SPEC)
    digest = sha(SPEC)
    for q in cfg["panels"][panel]:
        for a in ARMS:
            f = raw(panel, a, q["id"])
            if partial and not f.exists():
                continue
            r = read(f)
            if a == "verified" or a == "uniform" and panel == "previous":
                assert (
                    r["checkpoint_sha256"]
                    == spec["weights_sha256"][int(a == "verified")]
                )
            else:
                assert r["bank_design_sha256"] == digest
            assert (r["arm"], r["id"], r["site"], r["depth"], tuple(r["sources"])) == (
                a,
                q["id"],
                q["site"],
                24,
                W8,
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def score(panel):
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    cfg = read(DESIGN)
    ids = [q["id"] for q in cfg["panels"][panel]]
    gold = read(
        PARENT / "dev-gold.json" if panel == "previous" else ROOT / "fresh-gold.json"
    )
    blind = blind_readings()
    rows = {a: {} for a in ARMS}
    for q, r, k in samples(panel):
        v = blind.get(k) or extract(r)
        if v is None:
            return False
        i = q["id"]
        rows[r["arm"]][i] = {
            "correct": v["answer"] is not None
            and Fraction(v["answer"]) == Fraction(gold[str(i)]),
            "answer": v["answer"],
            "key": k,
            "eos": r["eos"],
        }
    assert all(set(d) == set(ids) for d in rows.values())
    data = {
        a: np.asarray([r[i]["correct"] for i in ids], dtype=np.int8)
        for a, r in rows.items()
    }
    inter = data["verified"] - data["kv-only"] - data["gdn-only"] + data["uniform"]
    boot = np.random.default_rng(27112872).choice(inter, (30000, len(ids))).mean(1)
    pairs = {
        a + " vs " + b: math_pair(rows[a], rows[b], ids)
        for a in ARMS
        for b in ARMS
        if ARMS.index(a) > ARMS.index(b)
    }
    gains = {}
    for label, condition in (
        ("joint_gains", (False, True)),
        ("joint_losses", (True, False)),
    ):
        sub = [
            i
            for i in ids
            if (rows["uniform"][i]["correct"], rows["verified"][i]["correct"])
            == condition
        ]
        gains[label] = {
            f"gdn={g},kv={k}": sum(
                rows["gdn-only"][i]["correct"] == g
                and rows["kv-only"][i]["correct"] == k
                for i in sub
            )
            for g in (False, True)
            for k in (False, True)
        }
    shared = read(ROOT / (panel + "-scores.json"))["rows"]["verified"]
    assert all(
        rows["verified"][i]["key"] == shared[str(i)]["key"]
        and rows["verified"][i]["correct"] == shared[str(i)]["correct"]
        for i in ids
    )
    save(
        FOLDER / (panel + "-scores.json"),
        {
            "panel": panel,
            "spec_sha256": sha(SPEC),
            "n": len(ids),
            "correct": {a: int(v.sum()) for a, v in data.items()},
            "interaction": {
                "delta": float(inter.mean()),
                "paired_bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
            },
            "pairs": pairs,
            "joint_by_single": gains,
            "rows": rows,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=(
            "prepare",
            "local",
            "diamond",
            "x570",
            "score-fresh",
            "score-previous",
            "export",
        ),
    )
    p.add_argument("first", nargs="?", choices=("uniform", *HYBRID), default="gdn-only")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "export":
        if args.first not in HYBRID:
            p.error("choose gdn-only or kv-only to export")
        export_group(args.first)
    elif args.action.startswith("score-"):
        if not score(args.action.removeprefix("score-")):
            p.exit(1, "blind extraction is still incomplete\n")
    else:
        worker(
            args.action,
            [args.first, *[a for a in (*HYBRID, "uniform") if a != args.first]],
        )
