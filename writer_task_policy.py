"""Freeze matched trajectory supervision and evaluate the W8 Writer on disjoint GSM8K panels."""

import argparse
import fcntl
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from writer_followup import RUN as ORACLE
from writer_followup import generate, read, save
from writer_kv23 import RUN
from writer_placement import MODEL, chat_ids, data, load

ROOT = RUN / "task-policy"
DESIGN = ROOT / "design.json"
LEARNED = ("uniform", "conditional", "shuffled")
ARMS = ("W8", "W0", *LEARNED)
PANELS = ("fresh", "previous")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"Frozen design changed: {path}")
    save(path, obj)


def fresh_panel(train_ids, previous_panels, count, seed):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from depth_study import read_rows
    from writer_retention_dev import normalized

    source = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    coverage = read(RUN / "coverage-design.json")
    excluded = {
        normalized(source[i]["question"])
        for i in set(train_ids) | set(coverage["replaced_math"])
    }
    for panel in (
        *previous_panels,
        coverage["coverage-dev"],
        read(RUN / "retention-design.json")["retention-dev"],
        read(ORACLE / "design.json")["panels"]["val"],
    ):
        excluded.update(normalized(q["question"]) for q in panel)
    test = next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    excluded.update(
        map(normalized, pq.read_table(test, columns=["question"]).column(0).to_pylist())
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    candidates = list(range(len(source)))
    random.Random(seed).shuffle(candidates)
    new = []
    gold = {}
    for i in candidates:
        question = source[i]["question"].strip()
        k = normalized(question)
        if k in excluded:
            continue
        excluded.add(k)
        slot = len(new) * 13 % 32
        new.append(
            {
                "id": i,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if slot < 16 else "diamond" if slot < 31 else "x570",
            }
        )
        gold[str(i)] = source[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if len(new) == count:
            break
    assert len(new) == count
    return new, gold


def prepare():
    trajectory = RUN / "ridge-task-trajectories.json"
    manifest = read(trajectory)
    original = data()["train"]
    assert (
        hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        == manifest["train_sha256"]
    )
    by_id = {r["id"]: r for r in manifest["rows"]}
    prompts = {q["id"]: q["ids"] for q in read(RUN / "ridge-design.json")["rollouts"]}
    train = []
    for r in original:
        i = r["id"]
        ids = r["ids"]
        first = 0
        kind = "c4"
        if r["source"] == "gsm8k-train":
            entry = by_id[i]
            kind = entry["kind"]
            p = prompts[i]
            assert ids[: len(p)] == p
            tokens = (
                ids[len(p) :]
                if kind == "human-reference"
                else read(Path(entry["source"]))[entry["token_field"]]
            )
            assert (
                len(tokens) == entry["answer_tokens"]
                and hashlib.sha256(str(tokens).encode()).hexdigest()
                == entry["answer_ids_sha256"]
            )
            ids = p + tokens
            first = len(p) - 1
        last = len(ids) - 2
        ix = [first + j * (last - first) // 47 for j in range(48)]
        assert len(set(ix)) == 48 and min(ix) >= 0 and max(ix) == last
        train.append(
            {"source": r["source"], "id": i, "kind": kind, "ids": ids, "positions": ix}
        )
    # Shuffle the teacher assignment within ordered sequence-length groups to preserve the mix
    # in each group while breaking the link to this particular question's numeric outcome.
    mathrows = sorted(
        (r for r in train if r["kind"] != "c4"), key=lambda r: (len(r["ids"]), r["id"])
    )
    rng = random.Random(27112832)
    for j in range(0, len(mathrows), 48):
        group = mathrows[j : j + 48]
        flags = [r["kind"] == "preserve-w8" for r in group]
        rng.shuffle(flags)
        for r, flag in zip(group, flags, strict=True):
            r["shuffled_w8"] = flag
    assert sum(r.get("shuffled_w8", False) for r in train) == 322 and len(train) == 768
    trainfile = ROOT / "train.json"
    freeze(trainfile, train)

    old = read(RUN / "online-pulse-design.json")["panel"]
    new, gold = fresh_panel(by_id, [old], 512, 27112831)
    assert len(old) == 256
    freeze(ROOT / "fresh-gold.json", gold)
    freeze(
        DESIGN,
        {
            "panels": {"fresh": new, "previous": old},
            "arms": list(ARMS),
            "train_sha256": sha(trainfile),
            "trajectories_sha256": sha(trajectory),
            "fresh_seed": 27112831,
            "shuffle_seed": 27112832,
            "banks": [21, 22, 23],
            "depth": 24,
            "steps": 768,
            "positions_per_step": 48,
            "ce_math_weight": 1.0,
            "peak_lr": 6e-5,
            "teachers": "Uniform uses frozen W0 everywhere. Conditional uses frozen W8 on the 322 math questions it solved, W0 on the 62 it missed. Shuffled uses W8 on 322 length-stratified randomly assigned math questions. All use W0 for C4. At math steps all have the same equal-weight trajectory-token negative log likelihood and forward teacher KL; C4 uses KL only.",
            "primary": "Fresh 512: paired final numeric accuracy of conditional vs uniform and conditional vs shuffled, with simultaneous 95% intervals across these two contrasts. Also report conditional vs W8, gains/losses and retention within four native/W8 correctness strata. Previous 256 is a separate development replication. No checkpoint selection; fixed final step.",
            "protocol": "Same sequence, 48 distinct evenly spaced prediction positions per sequence (math answer only), optimizer/schedule and W8 initialization. Train only existing GDN21/22 K,V,a,b and Attention23 K,V. No artificial EOS on observed traces. At inference use each trained checkpoint alone, full 24 layers, greedy cap 2048. Same GPU family per question in every arm. The 263-question holdout stays sealed.",
        },
    )
    print(
        "training kinds",
        Counter(r["kind"] for r in train),
        "teacher assignment changes",
        sum(r.get("shuffled_w8", False) != (r["kind"] == "preserve-w8") for r in train),
    )


def install(model, arm, folder=ROOT):
    from safetensors.torch import load_file

    from writer_alignment import WriterWeights

    checkpoint = folder / (arm + ".safetensors")
    digest = sha(checkpoint)
    assert digest == read(folder / (arm + "-train.json"))["checkpoint_sha256"]
    w = WriterWeights(model.model.language_model.layers, (21, 22, 23))
    w.load_state_dict(load_file(str(checkpoint)))
    w.install()
    return digest


def worker(site, arms):
    import torch

    model, tok = load()
    spec = read(DESIGN)
    for arm in arms:
        digest = install(model, arm) if arm in LEARNED else None
        for panel in PANELS:
            if panel == "previous" and not digest:
                continue
            for q in spec["panels"][panel]:
                if q["site"] != site:
                    continue
                path = ROOT / panel / arm / f"{q['id']}.json"
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".claim").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists():
                        continue
                    with torch.inference_mode():
                        out = generate(
                            model, tok, q, "W8" if digest else arm, max_new_tokens=2048
                        )
                    save(
                        path,
                        {**out, "arm": arm, "site": site, "checkpoint_sha256": digest},
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    parser.add_argument(
        "arm", nargs="?", choices=(*ARMS, "bases", "learn-u", "learn-c", "learn-s")
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        if args.arm == "bases":
            order = ("W8", "W0")
        elif args.arm in ("learn-u", "learn-c", "learn-s"):
            index = ("learn-u", "learn-c", "learn-s").index(args.arm)
            order = LEARNED[index:] + LEARNED[:index]
        elif args.arm in ARMS:
            order = (args.arm,)
        else:
            parser.error("evaluation requires an arm")
        worker(args.action, order)
