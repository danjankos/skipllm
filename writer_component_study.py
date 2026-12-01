"""Register component-level W8 study and its once-only final comparison."""

import argparse
import random
from pathlib import Path

from writer_followup import RUN as PRIOR
from writer_followup import read, save
from writer_kv23 import RUN
from writer_placement import MODEL, chat_ids, data


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from depth_study import read_rows

    previous = read(RUN / "design.json")
    prior_panels = read(PRIOR / "design.json")["panels"]
    history = data()
    used = {
        row["id"]
        for row in history["math"] + previous["diagnostic"] + previous["confirm"]
    }
    for study in ("study", "fresh-study"):
        for key, values in read(Path(f"results/three-cycles/{study}.json")).items():
            if key == "ids" or key.endswith("_ids"):
                used.update(map(int, values))
    records = pq.read_table(
        next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    ).to_pylist()
    train = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    seen = {records[i]["question"].strip() for i in used}
    seen.update(r["question"].strip() for r in prior_panels["val"])
    seen.update(
        train[r["id"]]["question"].strip()
        for r in history["train"]
        if r["source"] == "gsm8k-train"
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    order = list(range(len(records)))
    random.Random(27112724).shuffle(order)
    fresh = []
    gold = {}
    for i in order:
        question = records[i]["question"].strip()
        if i in used or question in seen:
            continue
        seen.add(question)
        slot = len(fresh) * 13 % 32
        fresh.append(
            {
                "id": i,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if slot < 16 else "x570" if slot == 31 else "diamond",
            }
        )
        gold[str(i)] = (
            records[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        )
    assert len(fresh) == 263 and len(previous["confirm"]) == 192
    design = {
        "component-dev": previous["confirm"],
        "component-test": fresh,
        "primary": "If V-only gains final math answers over both W8 and K-only on the reused 192, run one primary comparison V-only vs W8 on all 263 remaining disjoint test questions. Do not select by test results.",
        "source-study": "If V-only also nets positive on fresh 263, compare the layer-23 V projection trained at source 16 vs 20 on the reused 192, with each untrained control. Keep K source 20 and all other banks fixed. This follow-up is exploratory.",
        "mechanism": "Full 24-reader W8. Within each FA bank 19 and 23 compare its reader-entry source to a source exactly three layers earlier, on fixed passages. Keep other memory reads fixed. Test V-only, K-only, both, matched relative V perturbations, and post-block hidden perturbations.",
    }
    path = RUN / "component-design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Registration differs")
    save(path, design)
    save(RUN / "component-gold.json", gold)


def lock():
    results = read(RUN / "component-dev-scores.json")["stats"]
    counts = {a: v["correct"] for a, v in results.items()}
    decision = {
        "open_test": counts["v23"] > max(counts["k23"], counts["W8"]),
        "counts": counts,
    }
    path = RUN / "component-gate.json"
    if path.exists() and read(path) != decision:
        raise ValueError("Locked development scores differ")
    save(path, decision)
    print(decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "lock"])
    prepare() if p.parse_args().action == "prepare" else lock()
