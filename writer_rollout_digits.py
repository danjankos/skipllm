"""Probe a wrong versus correct digit after an archived W8 reasoning prefix."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from fractions import Fraction

import torch
from transformers import AutoTokenizer

from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_kv23_train import install
from writer_placement import MODEL, load

DESIGN = RUN / "rollout-digit-design.json"
SITES = ("local", "diamond", "x570")
ARMS = ("W0", "W8", "target23")
TERMINAL = re.compile(
    r"(?:^|\n)[ \t]*(?:\#\#\#\#[ \t]*)?([+-]?\d[\d,]*(?:\.\d+)?)\s*\Z"
)


def archived_w8(split, i):
    raw_path = RUN / split / "W8" / f"{i}.json"
    if split == "retention-long" and not raw_path.exists():
        raw = read(RUN / "retention-dev" / "W8" / f"{i}.json")
        assert raw["eos"]
        return raw
    return read(raw_path)


def prepare():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    panel, counts = [], defaultdict(Counter)
    for split, design in (
        ("retention-long", "retention"),
        ("coverage-dev", "coverage"),
    ):
        rows = read(RUN / (split + "-scores.json"))["rows"]
        for q in read(RUN / (design + "-design.json"))[design + "-dev"]:
            i = str(q["id"])
            w8, native = (rows[a][i] for a in ("W8", "W0"))
            if w8["correct"] and native["correct"]:
                continue
            group = "recover" if not w8["correct"] else "preserve"
            stat = counts[split + "/" + group]
            stat["source_questions"] += 1
            raw = archived_w8(split, i)
            assert (
                raw["id"] == q["id"]
                and raw["site"] == q["site"]
                and raw["steps"] - int(raw["eos"]) == w8["tokens"]
                and raw["eos"] == w8["eos"]
            )
            text = raw["text"]
            m = TERMINAL.search(text)
            if (
                not m
                or w8["answer"] is None
                or Fraction(m[1].replace(",", "")) != Fraction(w8["answer"])
            ):
                continue
            stat["unambiguous_terminal"] += 1
            other = w8["gold"] if group == "recover" else native["answer"]
            if other is None or Fraction(other).denominator != 1:
                continue
            alt = str(int(Fraction(other)))
            encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            generated = encoded.input_ids
            if (
                hashlib.sha256(str(generated).encode()).hexdigest()
                != raw["generated_ids_sha256"]
            ):
                continue
            stat["exact_token_replay"] += 1
            replacement = tok.encode(text[: m.start(1)] + alt, add_special_tokens=False)
            j = next(
                (k for k, (a, b) in enumerate(zip(generated, replacement)) if a != b),
                None,
            )
            if j is None:
                continue
            start, end = encoded.offset_mapping[j]
            chosen, foil = generated[j], replacement[j]
            if not (
                m.start(1) <= start < end <= m.end(1)
                and all(re.fullmatch("[0-9]", tok.decode([v])) for v in (chosen, foil))
            ):
                continue
            panel.append(
                {
                    "id": q["id"],
                    "split": split,
                    "site": raw["site"],
                    "group": group,
                    "native_original_correct": native["correct"],
                    "ids": q["ids"] + generated[:j],
                    "w8_generated_digit": chosen,
                    "gold_digit": foil if group == "recover" else chosen,
                    "wrong_digit": chosen if group == "recover" else foil,
                }
            )
            stat["different_digits_scored"] += 1
    assert len(panel) == len({r["id"] for r in panel})
    save(
        DESIGN,
        {
            "counts": counts,
            "panel": panel,
            "protocol": "Selected from two scored GSM8K development panels. Replay the exact prompt and generated W8 token IDs up to the first differing single digit between the explicit final numeric answer and the alternative. For W8 errors the alternative is gold; for W8 correct/native wrong it is the native error. Each arm processes the same fixed prefix under its own 24-layer route in one prefill on the original GPU family. Descriptive conditional probe, not new free generation.",
        },
    )


@torch.inference_mode()
def evaluate(site):
    model, _ = load()
    panel = [r for r in read(DESIGN)["panel"] if r["site"] == site]
    gpu = torch.cuda.get_device_name()
    assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[site] in gpu
    out = {}
    for arm in ARMS:
        if arm == "target23":
            install(model, arm)
        rows = {}
        with route(model, () if arm == "W0" else W8, 24):
            for r in panel:
                ids = torch.tensor([r["ids"]], device=model.device)
                logits = (
                    model(input_ids=ids, use_cache=False, logits_to_keep=1)
                    .logits[0, -1]
                    .float()
                )
                gap = logits[r["gold_digit"]] - logits[r["wrong_digit"]]
                rows[r["id"]] = {
                    "argmax": logits.argmax().item(),
                    "gold_minus_wrong_logit": gap.item(),
                }
        out[arm] = rows
    save(RUN / f"rollout-digit-{site}.json", {"gpu": gpu, "rows": out})


def summarize():
    panel = read(DESIGN)["panel"]
    repeated = {}
    for r in panel:
        text = archived_w8(r["split"], r["id"])["text"]
        terminal = TERMINAL.search(text)
        earlier = re.findall(
            r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",
            text[: terminal.start()],
        )
        repeated[r["id"]] = bool(earlier) and Fraction(
            earlier[-1].replace(",", "")
        ) == Fraction(terminal[1].replace(",", ""))
    results = {a: {} for a in ARMS}
    for s in SITES:
        scores = read(RUN / f"rollout-digit-{s}.json")["rows"]
        for a in ARMS:
            assert set(scores[a]) == {str(r["id"]) for r in panel if r["site"] == s}
            results[a].update(scores[a])
    totals = {}
    for group in ("recover", "preserve"):
        selected = [r for r in panel if r["group"] == group]
        for label, rows in (
            ("all", selected),
            ("native_right", [r for r in selected if r["native_original_correct"]]),
            ("native_wrong", [r for r in selected if not r["native_original_correct"]]),
        ):
            if not rows:
                continue
            arms = {}
            for a in ARMS:
                raw = results[a]
                arms[a] = {
                    "argmax_gold": sum(
                        raw[str(r["id"])]["argmax"] == r["gold_digit"] for r in rows
                    ),
                    "argmax_wrong": sum(
                        raw[str(r["id"])]["argmax"] == r["wrong_digit"] for r in rows
                    ),
                    "gold_higher_than_wrong": sum(
                        raw[str(r["id"])]["gold_minus_wrong_logit"] > 0 for r in rows
                    ),
                    "gold_tied_with_wrong": sum(
                        raw[str(r["id"])]["gold_minus_wrong_logit"] == 0 for r in rows
                    ),
                }
            totals[group + "/" + label] = {
                "n": len(rows),
                "last_numeric_literal_before_terminal_line_equals_terminal_answer": sum(
                    repeated[r["id"]] for r in rows
                ),
                "arms": arms,
                "w8_prefill_reproduced_original_digit": sum(
                    results["W8"][str(r["id"])]["argmax"] == r["w8_generated_digit"]
                    for r in rows
                ),
            }
    save(
        RUN / "rollout-digit-summary.json",
        {"coverage": read(DESIGN)["counts"], "groups": totals},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "summarize", *SITES))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "summarize":
        summarize()
    else:
        evaluate(action)
