"""Paired Writer Placement search and causal memory/depth ablations on Qwen3.5-2B."""

import argparse
import fcntl
import hashlib
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch

from writer_bridge import relocated
from writer_placement import MODEL, chat_ids, data, load
from writer_trial import conditional

RUN = Path("results/writer-oracle")
LAYOUTS = {
    "W0": (),
    "W2": (16, 20),
    "W3": (16, 18, 20, 22),
    "W7": (16, 18, 20),
    "W8": (16, 17, 18, 19, 20),
    "W9": (16, 17, 20),
    "W10": (16, 19, 20),
    "W11": (16, 17, 18, 19),
    "W12": (16, 17, 18),
}
FAMILY = ("W2", "W7", "W8", "W9", "W10")
SEED = 2026112701


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from depth_study import read_rows

    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    previous = data()
    avoid_train = {r["id"] for r in previous["train"] if r["source"] == "gsm8k-train"}
    avoid_test = {r["id"] for r in previous["math"]}
    for f in ["fresh-study", "study"]:
        for k, v in read(Path(f"results/three-cycles/{f}.json")).items():
            if k.endswith("_ids") or k == "ids":
                avoid_test.update(int(i) for i in v)
    sources = read(Path("results/front-three/data.json"))["sources"]
    train = read_rows(Path(sources["gsm8k_train"]["path"]))
    test = pq.read_table(
        next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    ).to_pylist()
    seen = {r["question"].strip() for r in previous["math"]}
    seen.update(train[i]["question"].strip() for i in avoid_train)
    seen.update(test[i]["question"].strip() for i in avoid_test)
    panels, gold = {}, {}
    for split, records, avoid, count in [
        ("val", train, avoid_train, 48),
        ("test", test, avoid_test, 96),
    ]:
        pool = [
            i
            for i, r in enumerate(records)
            if i not in avoid and r["question"].strip() not in seen
        ]
        rows = []
        for i in rng.sample(pool, len(pool)):
            question = records[i]["question"].strip()
            if question in seen:
                continue
            slot = (len(rows) * 13) % 32
            rows.append(
                {
                    "id": i,
                    "question": question,
                    "ids": chat_ids(tok, question),
                    "site": "local"
                    if slot < 16
                    else "x570"
                    if slot == 31
                    else "diamond",
                }
            )
            gold[f"{split}/{i}"] = (
                records[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            )
            seen.add(question)
            if len(rows) == count:
                break
        assert len(rows) == count
        panels[split] = rows
    design = {
        "seed": SEED,
        "layouts": LAYOUTS,
        "panels": panels,
        "max_new_tokens": 1024,
        "selection": "Most final answers correct on validation among max-entry-20 layouts; ties by smaller WikiText validation KL then numeric layout ID.",
        "confirmation": "W0,W2,W3,W7,W8 and the locked validation winner. Own and teacher-memory at 20/22/24 on all 96; GDN-only/KV-only at each depth and own 21/23 on first 32. Identical GPU family per question for every arm.",
        "state": "Teacher full-depth consumes only the student's prompt and emitted tokens. Suffix GDN state intervention preserves student's GDN q; full teacher-query + memory is an identity control.",
        "previous_data_sha256": read(Path("results/writer-placement/study.json"))[
            "data_sha256"
        ],
    }
    path = RUN / "design.json"
    if path.exists() and read(path) != json.loads(json.dumps(design)):
        raise ValueError("Frozen design differs")
    save(path, design)
    save(RUN / "gold.json", gold)


def config(arm):
    if arm in LAYOUTS:
        return LAYOUTS[arm], 24, "own"
    mode, depth = arm.split("-")
    return LAYOUTS["W2"], int(depth), mode


def route(model, sources, depth, keep_tail=False):
    if keep_tail:
        # Execute the same mandatory writer prefix and the last (depth-floor) readers.
        floor = max(sources)
        if not floor <= depth <= 24:
            raise ValueError("Requested depth does not include all writer inputs")
        return relocated(
            model.model.language_model.layers,
            16,
            [24],
            sources=sources,
            skip_readers=range(floor, 24 - (depth - floor)),
        )
    return (
        relocated(model.model.language_model.layers, 16, [depth], sources=sources)
        if sources
        else nullcontext()
    )


def tasks(site):
    design = read(RUN / "design.json")
    for split, rows in design["panels"].items():
        for i, row in enumerate(rows):
            if row["site"] != site:
                continue
            arms = (
                list(LAYOUTS)
                if split == "val"
                else [
                    "W0",
                    "W2",
                    "W3",
                    "W7",
                    "W8",
                    "own-22",
                    "own-20",
                    "both-24",
                    "both-22",
                    "both-20",
                ]
            )
            if split == "test":
                if (RUN / "frontier-confirmation.json").exists():
                    arms.extend(["W11", "W12"])
                if (RUN / "selection.json").exists():
                    arms.append(read(RUN / "selection.json")["winner"])
                if i < 32:
                    arms += [
                        "own-21",
                        "own-23",
                        "exact-20",
                        "exact-22",
                        "tail-21",
                        "tail-22",
                        "tail-23",
                    ] + [f"{m}-{d}" for d in (24, 22, 20) for m in ("gdn", "kv")]
            for arm in dict.fromkeys(arms):
                yield split, row, arm


@torch.inference_mode()
def greedy_decode(model, tok, row, step, *, max_new_tokens=1024, expected_prefix=None, forced_prefix=(), record_span=None):
    ids = torch.tensor([row["ids"]], device=model.device)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    cache = None
    result = []
    if max_new_tokens < 1:
        raise ValueError("At least one generation step is required")
    if len(forced_prefix) >= max_new_tokens or stops.intersection(forced_prefix):
        raise ValueError("A forced prefix must allow at least one free continuation token")
    prefix_disagreements = 0
    for index in range(max_new_tokens):
        out = step(ids, cache)
        cache = out.past_key_values
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        token = int(ids.item())
        if index < len(forced_prefix) and token != forced_prefix[index]:
            prefix_disagreements += 1
            token = forced_prefix[index]
            ids.fill_(token)
        if token in stops:
            break
        result.append(token)
    verified = {}
    if expected_prefix is not None:
        n, digest = expected_prefix
        if (
            len(result) < n
            or hashlib.sha256(str(result[:n]).encode()).hexdigest() != digest
        ):
            raise ValueError(f"Generated prefix differs on question {row['id']}")
        verified = {"verified_prefix_tokens": n, "verified_prefix_sha256": digest}
    return {
        **verified,
        **({"prefix_argmax_disagreements": prefix_disagreements} if forced_prefix else {}),
        **({"span_token_ids": result[slice(*record_span)]} if record_span is not None else {}),
        "id": row["id"],
        "gpu": torch.cuda.get_device_name(),
        "steps": len(result) + int(token in stops),
        "eos": token in stops,
        "text": tok.decode(result, skip_special_tokens=True),
        "generated_ids_sha256": hashlib.sha256(str(result).encode()).hexdigest(),
    }


@torch.inference_mode()
def generate(model, tok, row, arm, *, max_new_tokens=1024, expected_prefix=None, record_span=None):
    src, depth, mode = config(arm)
    if mode == "exact":
        from writer_oracle import native_prefix

        ctx = native_prefix(model, depth)
    elif mode in ("own", "tail"):
        ctx = route(model, src, depth, keep_tail=mode == "tail")
    else:
        ctx = nullcontext()
    teacher = None

    def step(ids, student):
        nonlocal teacher
        if mode in ("own", "exact", "tail"):
            return conditional(model, ids, student)
        from writer_oracle import online_step

        out, teacher, _ = online_step(model, ids, student, teacher, depth, mode)
        return out

    with ctx:
        return {
            **greedy_decode(
                model,
                tok,
                row,
                step,
                max_new_tokens=max_new_tokens,
                expected_prefix=expected_prefix,
                record_span=record_span,
            ),
            "arm": arm,
            "depth": depth,
            "mode": mode,
            "sources": src,
        }


def worker(site, arms=None):
    model, tok = load()
    for split, row, arm in tasks(site):
        if arms and arm not in arms:
            continue
        dest = RUN / split / arm / f"{row['id']}.json"
        if dest.exists() or (
            config(arm)[2] != "own" and not (RUN / "oracle-ready.json").exists()
        ):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        claim = dest.with_suffix(".claim")
        with claim.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not dest.exists():
                save(dest, generate(model, tok, row, arm))
            # An interrupted process leaves only an unlocked file and can be retried.
            claim.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "worker"])
    p.add_argument("site", nargs="?")
    p.add_argument("--arms", nargs="+")
    a = p.parse_args()
    prepare() if a.action == "prepare" else worker(a.site, a.arms)
