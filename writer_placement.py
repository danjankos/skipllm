"""Search Qwen3.5-2B writer entry depths at fixed 24-layer execution."""

import argparse
import gzip
import hashlib
import json
import os
import random
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from depth_study import read_rows
from experiment import write_json
from writer_bridge import cache_fields, relocated
from writer_latency import MatrixCounts
from writer_trial import DATA, conditional, wiki

RUN = Path("results/writer-placement")
MODEL = Path(os.environ.get("WRITER_MODEL_PATH", "models/Qwen3.5-2B"))
FIXED = {
    "W0": (),
    "W1": (16,),
    "W2": (16, 20),
    "W3": (16, 18, 20, 22),
    "W4": (16, 18),
    "W5": (16, 22),
}
LOSS_ARMS = ("kl", "read", "kv-hidden", "aligned")
SEED = 271128


def load():
    m = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    return m.requires_grad_(False), AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True
    )


def chat_ids(tok, question):
    return tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": question
                + "\nShow your calculation, then write the final answer after ####.",
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rng = random.Random(SEED)
    old = dict(wiki("test", 32))
    fresh = [r for r in wiki("test", 128) if r[0] not in old][:96]
    articles = [*old.items(), *fresh]
    assert len(articles) == 128

    def article(row):
        i, s = row
        return {"id": i, "ids": tok.encode(s, add_special_tokens=False)[:129]}

    # Draw directly from validation/test parquet splits; no calibration passage occurs in training.
    test = [article(r) for r in articles]
    calibration = [article(r) for r in wiki("validation", 48)]
    used = {
        int(i)
        for p in [
            "results/three-cycles/study.json",
            "results/three-cycles/fresh-study.json",
        ]
        for k, v in json.loads(Path(p).read_text()).items()
        if k.endswith("_ids") or k == "ids"
        for i in v
        if isinstance(i, (str, int))
    }
    path = next((DATA / "gsm8k/main").glob("test-*.parquet"))
    gsm = pq.read_table(path).to_pylist()
    math = []
    for qid in rng.sample(sorted(set(range(len(gsm))) - used), 48):
        row = gsm[qid]
        math.append(
            {
                "id": qid,
                "question": row["question"],
                "gold": row["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
                "ids": chat_ids(tok, row["question"]),
            }
        )
    train = []
    meta = json.loads(Path("results/front-three/data.json").read_text())
    rows = read_rows(Path(meta["sources"]["gsm8k_train"]["path"]))
    for idx in rng.sample(range(len(rows)), len(rows)):
        row = rows[idx]
        ids = chat_ids(tok, row["question"]) + tok.encode(
            row["answer"], add_special_tokens=False
        )
        if len(ids) <= 192:
            train.append({"source": "gsm8k-train", "id": idx, "ids": ids})
            if len(train) == 384:
                break
    with gzip.open(meta["sources"]["c4"]["path"], "rt") as f:
        for idx, line in enumerate(f):
            s = json.loads(line)["text"]
            if len(s) < 720:
                continue
            ids = tok.encode(s[:2200], add_special_tokens=False)[:128]
            if len(ids) == 128:
                train.append({"source": "c4", "id": idx, "ids": ids})
                if len(train) == 768:
                    break
    assert len(train) == 768 and min(len(r["ids"]) for r in test + calibration) > 1
    rng.shuffle(train)
    data = {"train": train, "calibration": calibration, "test": test, "math": math}
    study = {
        "model": "Qwen3.5-2B",
        "seed": SEED,
        "fixed": FIXED,
        "W6_rule": "Choose second entry j=17..23 minimizing realized full-depth native-to-student KL on WikiText validation only. One vote per prediction. Ties choose shallower entry.",
        "test_splits": {
            "legacy_articles": 32,
            "fresh_articles": 96,
            "disjoint_math": 48,
        },
        "e8": {
            "sources": [16, 20],
            "steps": len(train),
            "tokens": sum(len(r["ids"]) - 1 for r in train),
            "arms": LOSS_ARMS,
            "peak_lr": 6e-5,
            "weights": {"read": 1.0, "kv": 0.25, "hidden": 0.25},
            "trainable": "Only tail write projections: GDN K,V rows and a,b; full attention K,V. GDN query rows and all readers frozen.",
            "loss": "Every arm computes all four terms with different coefficients, normalized MSE per branch and teacher-to-student KL. No routing; always 24 layers.",
        },
        "data_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
    }
    if (RUN / "study.json").exists() and json.loads(
        (RUN / "study.json").read_text()
    ) != json.loads(json.dumps(study)):
        raise ValueError("Existing writer study differs")
    write_json(RUN / "data.json", data)
    write_json(RUN / "study.json", study)


def data():
    d = json.loads((RUN / "data.json").read_text())
    saved = json.loads((RUN / "study.json").read_text())
    assert (
        hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
        == saved["data_sha256"]
    )
    return d


def context(model, sources):
    return (
        relocated(model.model.language_model.layers, 16, [24], sources=sources)
        if sources
        else nullcontext()
    )


def metrics(student, teacher, targets):
    teacher = teacher.float()
    student = student.float()
    lp = F.log_softmax(student, dim=-1)
    ref = F.log_softmax(teacher, dim=-1)
    return {
        "n": targets.numel(),
        "match": int((student.argmax(-1) == teacher.argmax(-1)).sum()),
        "nll": float(F.nll_loss(lp[0], targets[0], reduction="sum")),
        "kl": float((ref.exp() * (ref - lp)).sum()),
    }


def aggregate(rows):
    n = sum(r["n"] for r in rows)
    return {
        "n": n,
        "top1": sum(r["match"] for r in rows) / n,
        "nll": sum(r["nll"] for r in rows) / n,
        "kl": sum(r["kl"] for r in rows) / n,
    }


def forced(model, rows, layouts, teacher_context=nullcontext):
    out = {a: [] for a in layouts}
    for r in rows:
        ids = torch.tensor([r["ids"]], device=model.device)
        with teacher_context():
            ref = model(input_ids=ids[:, :-1], use_cache=False).logits
        for name, create_context in layouts.items():
            with create_context():
                z = model(input_ids=ids[:, :-1], use_cache=False).logits
            out[name].append({"id": r["id"], **metrics(z, ref, ids[:, 1:])})
    return out


def cached(model, rows, layouts):
    """Greedy choices on identical forced histories with a real evolving cache."""
    records = {a: [] for a in layouts}
    for row in rows:
        ids = torch.tensor([row["ids"]], device=model.device)

        def decode(sequence):
            pred = conditional(model, sequence[:, :48])
            series = []
            for t in range(48, 56):
                pred = conditional(model, sequence[:, t : t + 1], pred.past_key_values)
                series.append(pred.logits)
            return torch.cat(series, dim=1)

        ref = decode(ids)
        for name, make_context in layouts.items():
            with make_context():
                actual = decode(ids)
            records[name].append(
                {"id": row["id"], **metrics(actual, ref, ids[:, 49:57])}
            )
    return records


def step_cost(model, ids):
    """Count suffix writes and actual matrix operators for one cached step at position 40."""
    cache = conditional(model, ids[:, :40]).past_key_values
    counter = MatrixCounts()
    calls = Counter()
    with ExitStack() as hooks, counter:
        for i, layer in enumerate(model.model.language_model.layers[16:], 16):
            if layer.layer_type == "full_attention":
                module, names = layer.self_attn, ("k_proj", "v_proj")
            else:
                module, names = (
                    layer.linear_attn,
                    ("in_proj_qkv", "in_proj_a", "in_proj_b"),
                )
            for name in names:

                def count(module, args, output, key=(i, name), counts=calls):
                    counts[key] += 1

                handle = getattr(module, name).register_forward_hook(count)
                hooks.callback(handle.remove)
        output = conditional(model, ids[:, 40:41], cache)
    assert len(calls) == 22 and set(calls.values()) == {1}
    return {
        "suffix_writer_projection_calls": sum(calls.values()),
        "matrix_flops": counter.flops,
        "cache_bytes_41": sum(
            x.numel() * x.element_size()
            for _, x in cache_fields(output.past_key_values)
        ),
        "matrix_operand_bytes": counter.operand_bytes,
    }


@torch.inference_mode()
def search():
    model, _ = load()
    d = data()
    candidates = {str(j): (16, j) for j in range(17, 24)}

    def factories(layouts):
        return {n: lambda s=s: context(model, s) for n, s in layouts.items()}

    vals = forced(model, d["calibration"], factories(candidates))
    avg = {n: aggregate(v) for n, v in vals.items()}
    winner = min(candidates, key=lambda n: (avg[n]["kl"], int(n)))
    write_json(
        RUN / "selection.json",
        {"sources": candidates[winner], "calibration": avg, "rows": vals},
    )
    layouts = {**FIXED, "W6": candidates[winner]}
    distinct = {str(s): s for s in layouts.values()}
    runs = forced(model, d["test"], factories(distinct))
    decode = cached(model, d["test"][32:64], factories(distinct))
    ids = torch.tensor([d["test"][0]["ids"]], device=model.device)
    costs = {}
    for key, s in distinct.items():
        with context(model, s):
            costs[key] = step_cost(model, ids)
    assert len({r["cache_bytes_41"] for r in costs.values()}) == 1
    assert len({costs[str(s)]["matrix_flops"] for s in distinct.values() if s}) == 1
    write_json(
        RUN / "e7.json",
        {
            n: {
                "sources": s,
                "mandatory_reader_prefix": s[-1] if s else 24,
                "dependency_floor_if_writes_split_from_readers": s[-1] if s else 23,
                "optional_readers": 24 - s[-1] if s else 0,
                "executed_depth": 24,
                **costs[str(s)],
                "cached": aggregate(decode[str(s)]),
                "cached_rows": decode[str(s)],
                "legacy": aggregate(runs[str(s)][:32]),
                "fresh": aggregate(runs[str(s)][32:]),
                "rows": runs[str(s)],
            }
            for n, s in layouts.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "search"])
    a = p.parse_args()
    prepare() if a.action == "prepare" else search()
