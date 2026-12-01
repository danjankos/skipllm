"""Fixed-entry-20 factorial intervention on the two displaced recurrent banks."""

import argparse
from contextlib import ExitStack

import numpy as np
import torch

from writer_bridge import cache_fields, relocated
from writer_followup import read, save
from writer_kv23 import RUN
from writer_trial import conditional

SPLIT = "gdn-placement"
DESIGN = RUN / "gdn-placement-design.json"
MOVED = {"W8": (), "gdn21-18": (21,), "gdn22-18": (22,), "gdn21-22-18": (21, 22)}
A, B, AB = tuple(MOVED)[1:]


def mapping(arm):
    return {i: 18 if i in MOVED[arm] else min(i, 20) for i in range(16, 24)}


def prepare():
    panels = [
        ("enriched", read(RUN / "bank-recovery-design.json")["bank-recovery"]),
        ("natural", read(RUN / "coverage-design.json")["coverage-dev"]),
    ]
    rows = [{**r, "panel": name} for name, questions in panels for r in questions]
    assert len(rows) == len({r["id"] for r in rows}) == 608
    design = {
        SPLIT: rows,
        "maps": {a: {str(i): v for i, v in mapping(a).items()} for a in MOVED},
        "primary": "Paired final math correctness on previously drawn natural 512. Two-sided 95% simultaneous Bonferroni-bootstrap intervals over the two marginal main effects and their interaction, 50,000 question-level resamples. No post-hoc selection on the enriched 96.",
        "intervention": "Two factors: W8 vs moving only the target GDN bank source from entry 20 to entry 18, a fixed two-layer contrast. GDN fused Q/K/V, convolution and delta updates move together, reader gate stays at the reader. Bank 23 K/V stays at 20. Full 24 layers, matched prompt, device, greedy decoding to EOS or 2048. No training.",
        "secondary": "Existing independent enriched 96 from the first 512; native-only, W8-only and agreement strata. Report final gains/losses and switched items. The natural and enriched panels have disjoint questions and different sampling.",
    }
    if DESIGN.exists() and read(DESIGN) != design:
        raise ValueError("Frozen GDN placement design differs")
    save(DESIGN, design)
    keys = {
        "enriched": read(RUN / "retention-gold.json"),
        "natural": read(RUN / "coverage-gold.json"),
    }
    save(
        RUN / "gdn-placement-gold.json",
        {str(r["id"]): keys[r["panel"]][str(r["id"])] for r in rows},
    )


def samples(partial, *, panel=None, arms=("W0", *MOVED)):
    from answer_recovery import answer_key

    for q in read(DESIGN)[SPLIT]:
        if panel is not None and q["panel"] != panel:
            continue
        for arm in arms:
            folder = RUN / SPLIT
            if arm in ("W0", "W8"):
                if q["panel"] == "natural":
                    folder = RUN / "coverage-dev"
                else:
                    short = RUN / "retention-dev"
                    folder = (
                        short
                        if read(short / arm / f"{q['id']}.json")["eos"]
                        else RUN / "retention-long"
                    )
            path = folder / arm / f"{q['id']}.json"
            if partial and not path.exists():
                continue
            r = read(path)
            assert (r["id"], r["arm"], r["site"], r["depth"]) == (
                q["id"],
                arm,
                q["site"],
                24,
            )
            assert 0 < r["steps"] <= 2048 and (r["eos"] or r["steps"] == 2048)
            assert {"local": "4090", "x570": "9700", "diamond": "MI250"}[
                q["site"]
            ] in r["gpu"]
            if arm not in ("W0", "W8"):
                assert list(r["sources"]) == [16, 17, 18, 19, 20] and {
                    int(k): v for k, v in r["bank_sources"].items()
                } == mapping(arm)
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def contrasts(
    results, ids, *, arms=tuple(MOVED), labels=("move_21", "move_22", "interaction")
):
    w, a, b, ab = [
        np.asarray([results[arm][i]["correct"] for i in ids], dtype=float)
        for arm in arms
    ]
    per_question = np.stack(
        ((a - w + ab - b) / 2, (b - w + ab - a) / 2, ab - a - b + w)
    )
    rng = np.random.default_rng(27112761)
    # Reuse each draw for all three contrasts and bound temporary memory.
    means = np.concatenate(
        [
            per_question[:, rng.integers(len(ids), size=(500, len(ids)))].mean(-1)
            for _ in range(100)
        ],
        axis=1,
    )
    bounds = np.quantile(means, [0.05 / 6, 1 - 0.05 / 6], axis=1)
    return {
        name: {"difference": float(d.mean()), "simultaneous95": bounds[:, j].tolist()}
        for j, (name, d) in enumerate(zip(labels, per_question))
    }


def summarize(results):
    from writer_followup_score import math_pair

    rows = read(DESIGN)[SPLIT]
    assert all(set(results[a]) == {r["id"] for r in rows} for a in ("W0", *MOVED))

    def group(ids):
        return {
            "n": len(ids),
            "correct": {
                a: sum(v[i]["correct"] for i in ids) for a, v in results.items()
            },
            "truncated": {
                a: sum(not v[i]["eos"] for i in ids) for a, v in results.items()
            },
            "pairs": {
                a + " vs " + b: math_pair(results[a], results[b], ids)
                for a, b in ((A, "W8"), (B, "W8"), (AB, "W8"), (A, B), (AB, B), (AB, A))
            },
        }

    panels = {}
    for name in ("natural", "enriched"):
        ids = [r["id"] for r in rows if r["panel"] == name]
        strata = {}
        for native, w8 in ((True, False), (False, True), (True, True), (False, False)):
            subset = [
                i
                for i in ids
                if results["W0"][i]["correct"] == native
                and results["W8"][i]["correct"] == w8
            ]
            g = group(subset)
            g["correct_ids"] = {
                arm: [i for i in subset if results[arm][i]["correct"]] for arm in MOVED
            }
            pair_overlap = {"both": [], "only21": [], "only22": [], "neither": []}
            for i in subset:
                pattern = (results[A][i]["correct"], results[B][i]["correct"])
                label = {
                    (True, True): "both",
                    (True, False): "only21",
                    (False, True): "only22",
                    (False, False): "neither",
                }[pattern]
                pair_overlap[label].append(i)
            g["single_move_correct_overlap"] = pair_overlap
            strata[f"W0-{int(native)}_W8-{int(w8)}"] = g
        panels[name] = {**group(ids), "strata": strata}
        if name == "natural":
            panels[name]["factorial"] = contrasts(results, ids)
    save(RUN / (SPLIT + "-scores.json"), {"panels": panels, "rows": results})


@torch.inference_mode()
def audit(site):
    from writer_latency import MatrixCounts
    from writer_placement import load

    model, _ = load()
    layers = model.model.language_model.layers
    tokens = read(DESIGN)[SPLIT][0]["ids"]
    ids = torch.tensor([tokens], device=model.device)
    out = {}
    for arm in MOVED:
        banks = mapping(arm)
        checks = []
        cache = None
        with relocated(layers, 16, [24], source_by_bank=banks):
            for seq in (ids[:, :32], ids[:, 32:33]):
                entries, projections = {}, {}

                def record(store, key):
                    def hook(_m, args):
                        store.setdefault(key, []).append(args[0].detach())

                    return hook

                with ExitStack() as stack:
                    for j in (18, 20):
                        stack.enter_context(
                            layers[j].register_forward_pre_hook(record(entries, j))
                        )
                    for j in (21, 22, 23):
                        proj = layers[j].self_attn if j == 23 else layers[j].linear_attn
                        names = (
                            ("k_proj", "v_proj")
                            if j == 23
                            else ("in_proj_qkv", "in_proj_a", "in_proj_b")
                        )
                        for n in names:
                            stack.enter_context(
                                getattr(proj, n).register_forward_pre_hook(
                                    record(projections, (j, n))
                                )
                            )
                    counts = MatrixCounts()
                    with counts:
                        cache = conditional(model, seq, cache).past_key_values
                assert len(projections) == 8
                for (j, _), v in projections.items():
                    h = entries[banks[j]]
                    assert len(v) == len(h) == 1 and torch.equal(
                        v[0], layers[j].input_layernorm(h[0])
                    )
                checks.append(
                    {
                        "tokens": seq.shape[1],
                        "projection_inputs_checked": len(projections),
                        "matrix_flops": counts.flops,
                        "matrix_operand_bytes": counts.operand_bytes,
                        "cache_bytes": sum(
                            t.numel() * t.element_size() for _, t in cache_fields(cache)
                        ),
                    }
                )
        out[arm] = checks
    assert all(v == out["W8"] for v in out.values()) and all(
        v["matrix_flops"] > 0 for v in out["W8"]
    )
    save(
        RUN / f"gdn-placement-check-{site}.json",
        {"gpu": torch.cuda.get_device_name(), "observations": out},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "audit"))
    p.add_argument("site", nargs="?")
    args = p.parse_args()
    prepare() if args.action == "prepare" else audit(args.site)
