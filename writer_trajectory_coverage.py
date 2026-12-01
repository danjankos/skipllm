"""Match the actual examples, model passes and KL counts while varying target locations."""

import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from depth_study import read_rows
from writer_followup import RUN as ORACLE
from writer_followup import read, save
from writer_kv23 import RUN
from writer_placement import MODEL, chat_ids, data
from writer_retention_dev import normalized

ARMS = ("early-targets", "spread-targets")
SEED = 27112751


def prepare():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    records = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    train = data()["train"]
    rng = random.Random(SEED)
    math_slots = [i for i, row in enumerate(train) if row["source"] == "gsm8k-train"]
    excluded = {normalized(records[train[i]["id"]]["question"]) for i in math_slots}
    excluded.update(
        normalized(q["question"]) for q in read(ORACLE / "design.json")["panels"]["val"]
    )
    excluded.update(
        normalized(q["question"])
        for q in read(RUN / "retention-design.json")["retention-dev"]
    )
    test = next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    excluded.update(
        map(normalized, pq.read_table(test, columns=["question"]).column(0).to_pylist())
    )
    candidates = list(range(len(records)))
    rng.shuffle(candidates)
    panel, gold, lengths, seen = [], {}, {}, set(excluded)
    # Reserve the evaluation draw before selecting any new training trajectories.
    for idx in candidates:
        row = records[idx]
        question = row["question"].strip()
        if normalized(question) in seen:
            continue
        seen.add(normalized(question))
        site = len(panel) * 13 % 32
        panel.append(
            {
                "id": idx,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if site < 16 else "x570" if site == 31 else "diamond",
            }
        )
        gold[str(idx)] = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        lengths[str(idx)] = len(panel[-1]["ids"]) + len(
            tok.encode(row["answer"], add_special_tokens=False)
        )
        if len(panel) == 512:
            break
    slots = sorted(rng.sample(math_slots, 128), key=lambda i: len(train[i]["ids"]))
    candidates = iter(candidates)
    replaced = []
    for slot in slots:
        budget = len(train[slot]["ids"]) - 1
        for idx in candidates:
            row = records[idx]
            question = row["question"].strip()
            if normalized(question) in seen:
                continue
            prompt = chat_ids(tok, question)
            ids = prompt + tok.encode(row["answer"], add_special_tokens=False)
            # Both losses include every prompt target and at least 16 answer targets.
            if 192 < len(ids) <= 320 and budget - (len(prompt) - 1) >= 16:
                break
        else:
            raise ValueError("Could not fill matched trajectory slots")
        seen.add(normalized(question))
        last = len(ids) - 2
        start = len(prompt) - 1
        count = budget - start
        spread = list(range(start)) + [
            start + (k * (last - start)) // (count - 1) for k in range(count)
        ]
        assert len(set(spread)) == budget and spread[-1] == last and budget <= last
        train[slot] = {
            "id": idx,
            "source": "gsm8k-train",
            "ids": ids,
            "early_targets": list(range(budget)),
            "spread_targets": spread,
        }
        replaced.append(idx)
    assert len(panel) == 512 and len(set(replaced)) == 128
    positions = sum(len(r.get("early_targets", r["ids"][:-1])) for r in train)
    assert positions == 108100
    design = {
        "coverage-dev": panel,
        "seed": SEED,
        "arms": ["W0", "W8", "target23", *ARMS],
        "train_sha256": hashlib.sha256(
            json.dumps(train, sort_keys=True).encode()
        ).hexdigest(),
        "replaced_math": replaced,
        "steps": len(train),
        "positions": positions,
        "forward_positions": sum(len(r["ids"]) - 1 for r in train),
        "loss": "Frozen native-to-W8 KL at the same number of positions on each example; 128 complete longer math trajectories. Every prompt target retained. Compare first answer positions vs evenly spaced answer positions including the last. Same 768 full sequences, optimizer and seed; raw W8 weights in both arms.",
        "evaluation": "512 newly drawn GSM8K train questions disjoint from study training, previous Qwen development questions and official test question texts. Fixed greedy non-thinking decoding, calculation permitted, 2048-token cap. Primary paired final-answer accuracy spread-targets vs early-targets, bootstrap interval and exact McNemar. Secondary W8, native W0 and original target23 controls; paired gained/lost and truncations. One draw, one checkpoint per arm; official test remains sealed.",
    }
    for path, obj in [
        (RUN / "coverage-design.json", design),
        (RUN / "coverage-train.json", train),
        (RUN / "coverage-gold.json", gold),
        (RUN / "coverage-lengths.json", lengths),
    ]:
        if path.exists() and read(path) != obj:
            raise ValueError(f"Frozen coverage study differs: {path}")
        save(path, obj)


if __name__ == "__main__":
    prepare()
