"""Freeze a train-split evaluation panel for retention under the existing W8 checkpoints."""

import hashlib
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from depth_study import read_rows
from writer_followup import RUN as ORACLE
from writer_followup import read, save
from writer_kv23 import RUN
from writer_placement import MODEL, chat_ids, data


def normalized(text):
    return " ".join(text.split()).casefold()


def prepare():
    meta = read(Path("results/front-three/data.json"))["sources"]
    train = read_rows(Path(meta["gsm8k_train"]["path"]))
    history = data()
    used_ids = {int(r["id"]) for r in history["train"] if r["source"] == "gsm8k-train"}
    seen = {
        normalized(r["question"]) for r in read(ORACLE / "design.json")["panels"]["val"]
    }
    # De-duplicate against the official test questions by text only.
    test = next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    seen.update(
        map(
            normalized,
            pq.read_table(test, columns=["question"]).column("question").to_pylist(),
        )
    )
    seen.update(normalized(train[i]["question"]) for i in used_ids)
    candidates = [
        i for i, r in enumerate(train) if normalized(r["question"]) not in seen
    ]
    seed = 27112739
    random.Random(seed).shuffle(candidates)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    panel, gold = [], {}
    for i in candidates:
        question = train[i]["question"].strip()
        key = normalized(question)
        if key in seen:
            continue
        seen.add(key)
        slot = len(panel) * 13 % 32
        panel.append(
            {
                "id": i,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if slot < 16 else "x570" if slot == 31 else "diamond",
            }
        )
        gold[str(i)] = train[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if len(panel) == 512:
            break
    assert len(panel) == 512
    design = {
        "retention-dev": panel,
        "seed": seed,
        "dataset": "GSM8K train",
        "arms": ["W0", "W8", "target23"],
        "checkpoint_sha256": hashlib.sha256(
            (RUN / "target23/writer.safetensors").read_bytes()
        ).hexdigest(),
        "primary": "Full-panel paired final-answer accuracy of frozen target23 vs unmodified W8, 20000 question bootstrap replicates and two-sided exact McNemar.",
        "retention": "Within W0-correct: count restored W8 errors and lost W8 successes; report paired CI. Report the same contrast for W0-incorrect. Keep a positive estimate distinct from statistical confirmation.",
        "protocol": "512 new development questions, identical hardware per question across arms, full 24 layers, stated calculations accepted, greedy non-thinking decoding through EOS or 1024 tokens. No fitting, routing, checkpoint tuning, or release of the reserved 263.",
    }
    path = RUN / "retention-design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Frozen replication design differs")
    save(path, design)
    save(RUN / "retention-gold.json", gold)


if __name__ == "__main__":
    prepare()
