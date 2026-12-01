"""Audit the numeric targets from the actual GSM8K examples used for W8 distillation."""

import argparse
import re
from decimal import Decimal
from pathlib import Path

import torch

from depth_study import read_rows
from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_kv23_train import install
from writer_placement import chat_ids, data, load

ARMS = ("W0", "W8", "target23")
NUMBER = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def source_rows():
    source = read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"]
    return read_rows(Path(source["path"]))


def target_groups(tok, row, source):
    text = source["answer"]
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    prompt = chat_ids(tok, source["question"])
    assert prompt + encoded.input_ids == row["ids"]
    final = re.search(r"####\s*(" + NUMBER + r")\s*\Z", text)
    assert final, row["id"]
    spans = [("final", final.span(1))]
    for marked in re.finditer(r"<<([^<>]*)>>", text):
        match = re.search(r"=\s*(" + NUMBER + r")\s*\Z", marked[1])
        if match:
            start, end = match.span(1)
            spans.append(
                ("calculation", (marked.start(1) + start, marked.start(1) + end))
            )
    groups = []
    for kind, (start, end) in spans:
        positions = [
            len(prompt) + i
            for i, (left, right) in enumerate(encoded.offset_mapping)
            if any(ch.isdigit() for ch in text[max(start, left) : min(end, right)])
        ]
        assert positions
        groups.append({"kind": kind, "positions": positions})
    return groups, text.count("<<")


@torch.inference_mode()
def audit(arm):
    model, tok = load()
    if arm == "target23":
        install(model, arm)
    source = source_rows()
    records = {}
    with route(model, () if arm == "W0" else W8, 24):
        for row in data()["train"]:
            if row["source"] != "gsm8k-train":
                continue
            groups, annotations = target_groups(tok, row, source[row["id"]])
            ids = row["ids"]
            positions = [p for g in groups for p in g["positions"]]
            assert len(positions) == len(set(positions))
            inputs = torch.tensor([ids[:-1]], device=model.device)
            logits = model(input_ids=inputs, use_cache=False).logits[0]
            selected = logits[[p - 1 for p in positions]].float()
            labels = torch.tensor([ids[p] for p in positions], device=model.device)
            logp = selected.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
            records[row["id"]] = {
                "groups": groups,
                "marked_calculations": annotations,
                "labels": labels.tolist(),
                "top1": selected.argmax(-1).tolist(),
                "gold_logp": logp.tolist(),
            }
    assert len(records) == 384
    save(RUN / f"numeric-targets-{arm}.json", {"arm": arm, "rows": records})


def summarize():
    rows = {a: read(RUN / f"numeric-targets-{a}.json")["rows"] for a in ARMS}
    ids = set(rows["W0"])
    assert len(ids) == 384 and all(set(v) == ids for v in rows.values())
    source = source_rows()
    repeated = 0
    for i in ids:
        rationale, final = source[int(i)]["answer"].rsplit("####", 1)
        values = re.findall(r"<<[^<>]*?=\s*(" + NUMBER + r")\s*>>", rationale)
        if values and Decimal(values[-1].replace(",", "")) == Decimal(
            final.strip().replace(",", "")
        ):
            repeated += 1
    totals = {}
    for kind in ("final", "calculation"):
        spans = []
        for i in sorted(ids):
            ref = rows["W0"][i]
            assert all(
                rows[a][i]["groups"] == ref["groups"]
                and rows[a][i]["labels"] == ref["labels"]
                for a in ARMS
            )
            offset = 0
            for group in ref["groups"]:
                n = len(group["positions"])
                if group["kind"] == kind:
                    spans.append((i, list(range(offset, offset + n))))
                offset += n
            assert offset == len(ref["labels"])
        tokens = [(i, p) for i, target in spans for p in target]
        result = {}
        for arm, records in rows.items():
            hits = {
                (i, p): records[i]["top1"][p] == records[i]["labels"][p]
                for i, p in tokens
            }
            result[arm] = {
                "top1_correct_digit_tokens": sum(hits.values()),
                "first_digit_token_correct": sum(
                    hits[i, target[0]] for i, target in spans
                ),
                "all_digit_tokens_correct": sum(
                    all(hits[i, p] for p in target) for i, target in spans
                ),
                "mean_gold_nll": -sum(records[i]["gold_logp"][p] for i, p in tokens)
                / len(tokens),
            }
        paired = {"both_correct": 0, "native_only": 0, "w8_only": 0, "both_wrong": 0}
        for i, p in tokens:
            label = rows["W0"][i]["labels"][p]
            left, right = [rows[a][i]["top1"][p] == label for a in ("W0", "W8")]
            paired[
                {
                    (True, True): "both_correct",
                    (True, False): "native_only",
                    (False, True): "w8_only",
                    (False, False): "both_wrong",
                }[left, right]
            ] += 1
        totals[kind] = {
            "digit_tokens": len(tokens),
            "numeric_spans": len(spans),
            "arms": result,
            "native_w8": paired,
        }
    save(
        RUN / "numeric-targets-summary.json",
        {
            "training_examples": len(ids),
            "final_number_equals_last_numeric_calculator_result": repeated,
            "marked_calculations": sum(
                r["marked_calculations"] for r in rows["W0"].values()
            ),
            "protocol": "Frozen models, original 384 GSM8K training examples and exact IDs, full 24 layers. Each token follows the human reference prefix. Numeric spans cover the final #### number and numeric right-hand sides inside calculator annotations. Score tokens overlapping digits; all-token correctness uses teacher forcing within each span.",
            "summary": totals,
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("arm", choices=(*ARMS, "summarize"))
    arm = arg.parse_args().arm
    if arm == "summarize":
        summarize()
    else:
        audit(arm)
