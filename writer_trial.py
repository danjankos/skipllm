"""Training-free Qwen3.5-2B writer interventions on fixed text prefixes and open generation."""

import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from writer_bridge import cache_fields, compare_cache, relocated

RUN = Path("results/writer-trial")
DATA = Path("../moetodense/data")
LAYOUTS = {"compact": (16,), "spread": (16, 20)}


def save(name, data):
    path = RUN / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def wiki(split, count):
    (path,) = (DATA / "wikitext/wikitext-103-raw-v1").glob(split + "-*.parquet")
    texts = pq.read_table(path, columns=["text"]).column(0).to_pylist()
    rows = [i for i, t in enumerate(texts) if len(t) >= 700]
    return [(i, texts[i]) for i in random.Random(97260).sample(rows, count)]


def token_ids(tok, text):
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()


def conditional(model, ids, cache=None):
    return model(input_ids=ids, past_key_values=cache, use_cache=True)


def restoration(model, ids):
    layers = model.model.language_model.layers
    native = conditional(model, ids[:, :32])
    with relocated(layers, 16, [24], native_sources=True):
        split = conditional(model, ids[:, :32])
        assert compare_cache(native.past_key_values, split.past_key_values) and torch.equal(
            native.logits, split.logits
        )
        split = conditional(model, ids[:, 32:33], split.past_key_values)
    native = conditional(model, ids[:, 32:33], native.past_key_values)
    assert compare_cache(native.past_key_values, split.past_key_values) and torch.equal(
        native.logits, split.logits
    )
    checks = {}
    for name, sources in LAYOUTS.items():
        depth = [24]
        low = sources[-1]
        schedule = [low, 22, 24, low, low, 24, 22, 24]
        with relocated(layers, 16, depth, sources=sources):
            full = conditional(model, ids[:, :32])
            depth[0] = low
            mixed = conditional(model, ids[:, :32])
            assert compare_cache(full.past_key_values, mixed.past_key_values)
            for i, next_depth in enumerate(schedule):
                x = ids[:, 32 + i : 33 + i]
                depth[0] = 24
                full = conditional(model, x, full.past_key_values)
                depth[0] = next_depth
                mixed = conditional(model, x, mixed.past_key_values)
                assert compare_cache(full.past_key_values, mixed.past_key_values)
                if depth[0] == 24:
                    assert torch.equal(full.logits, mixed.logits)
            fields = list(cache_fields(full.past_key_values))
            checks[name] = {
                "schedule": schedule,
                "all_cache_tensors_equal": True,
                "restored_logits_bitwise_equal": True,
                "cache_fields": len(fields),
                "cache_bytes_at_40": sum(v.numel() * v.element_size() for _, v in fields),
            }
    save("cache-checks", {"split_native_prefill_and_decode_exact": True, "layouts": checks})


def collect_maps(model, tok):
    # Per-head reduced-rank ridge residual, fitted only on validation articles.
    xx = yy = None
    for _, text in wiki("validation", 16):
        ca = conditional(model, token_ids(tok, text)[:, :48]).past_key_values
        src = ca.layers[16].recurrent_states[0].float()
        target = ca.layers[20].recurrent_states[0].float()
        gram = src.transpose(-1, -2) @ src
        cross = src.transpose(-1, -2) @ (target - src)
        xx = gram if xx is None else xx + gram
        yy = cross if yy is None else yy + cross
    ridge = xx.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * 0.1
    coef = torch.linalg.solve(xx + ridge * torch.eye(xx.shape[-1], device=xx.device), yy)
    u, s, v = torch.linalg.svd(coef, full_matrices=False)
    return (u[:, :, :8] * s[:, :8].unsqueeze(1)) @ v[:, :8]


def compare_prediction(out, ref, targets):
    logits = out.logits.float()
    ref = ref.logits.float()
    loss = -logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ref_loss = -ref.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return {
        "tokens": targets.numel(),
        "same_top1": int((logits.argmax(-1) == ref.argmax(-1)).sum()),
        "delta_total_nll": float((loss - ref_loss).sum()),
    }


def perturbations(model, tok, rows):
    transform = collect_maps(model, tok)
    records = []
    for qid, text in rows:
        ids = token_ids(tok, text)[:, :58]
        base = conditional(model, ids[:, :48])
        # Clone history, preserve the current read exactly, then change only committed state.
        committed = conditional(model, ids[:, 48:49], copy.deepcopy(base.past_key_values))
        ref = conditional(model, ids[:, 49:57], copy.deepcopy(committed.past_key_values))
        for arm, idx, field in [(f"mute-write-{i}", i, "recurrent_states") for i in (4, 12, 20)] + [
            ("mute-conv-20", 20, "conv_states"),
            ("transfer-16-to-20", 20, "recurrent_states"),
            ("transfer-rank8", 20, "recurrent_states"),
        ]:
            cache = copy.deepcopy(committed.past_key_values)
            if arm.startswith("mute"):
                value = getattr(base.past_key_values.layers[idx], field)
            else:
                value = cache.layers[16].recurrent_states
                if arm.endswith("rank8"):
                    value = value + (value.float() @ transform).to(value.dtype)
            getattr(cache.layers[idx], field).copy_(value)
            pred = conditional(model, ids[:, 49:57], cache)
            records.append({"article": qid, "arm": arm, **compare_prediction(pred, ref, ids[:, 50:58])})
    summary = {}
    for arm in sorted({r["arm"] for r in records}):
        v = [r for r in records if r["arm"] == arm]
        n = sum(r["tokens"] for r in v)
        summary[arm] = {
            "n": n,
            "top1_agreement": sum(r["same_top1"] for r in v) / n,
            "delta_nll_per_token": sum(r["delta_total_nll"] for r in v) / n,
        }
    save(
        "state-interventions",
        {
            "prefix_tokens": 48,
            "current_read": "native for every arm; intervention after token 49",
            "future_logits": "next 8 outputs, chunked replay with fixed tokens for all arms",
            "rank8_calibration_articles": [i for i, _ in wiki("validation", 16)],
            "summary": summary,
            "records": records,
        },
    )


def oracle(model, tok, rows):
    layers = model.model.language_model.layers
    stats = defaultdict(Counter)
    for _, text in rows:
        ids = token_ids(tok, text)[:, :129]
        target = ids[:, 1:]

        def measure(inputs, labels):
            logits = model(input_ids=inputs[:, :-1], use_cache=False).logits.float()
            nll = torch.nn.functional.cross_entropy(logits[0], labels[0], reduction="sum")
            return logits.argmax(-1), float(nll)

        native, nll = measure(ids, target)
        stats["native"].update(n=target.numel(), nll=nll, match=target.numel())
        for name, sources in LAYOUTS.items():
            depth = [24]
            with relocated(layers, 16, depth, sources=sources):
                outputs = {}
                for d in range(sources[-1], 25, 2):
                    depth[0] = d
                    top, loss = measure(ids, target)
                    stats[f"{name}-{d}"].update(n=target.numel(), nll=loss, match=int((top == native).sum()))
                    outputs[d] = top
            # Tokenwise oracle relative to each converted model's own full path.
            selected = torch.full_like(native, 24)
            match_native = torch.zeros_like(native, dtype=torch.bool)
            for d in sorted(outputs, reverse=True):
                selected[outputs[d] == outputs[24]] = d
                match_native |= outputs[d] == native
            counts = stats[f"{name}-oracle"]
            counts.update(n=target.numel(), depth_sum=int(selected.sum()), any_native=int(match_native.sum()))
            counts.update({f"depth_{d}": int((selected == d).sum()) for d in outputs})
    save(
        "writer-layouts",
        {
            "source": "WikiText-103-raw test",
            "article_ids": [i for i, _ in rows],
            "forced_tokens": "first 128 next-token predictions per article at most",
            "raw_totals": stats,
        },
    )


def panel():
    rng = random.Random(73918)
    rows = []
    colors = ["indigo", "amber", "copper", "silver", "coral", "jade", "orange", "cobalt"]
    for i in range(8):
        keys = [f"K{n}" for n in rng.sample(range(100, 990), 40)]
        vals = rng.sample(range(1000, 9999), len(keys))
        j = rng.randrange(len(keys))
        rows.append(
            (
                f"retrieval-{i}",
                "retrieval",
                "Directory: "
                + ", ".join(f"{k}={v}" for k, v in zip(keys, vals, strict=True))
                + f". What is the code for {keys[j]}? Reply with only that code.",
                str(vals[j]),
            )
        )
        boxes = ["red", "blue", "green"]
        ops = [(b, rng.choice(colors)) for b in boxes] + [
            (rng.choice(boxes), rng.choice(colors)) for _ in range(12)
        ]
        b = rng.choice(boxes)
        rows.append(
            (
                f"tracking-{i}",
                "tracking",
                "Each assignment replaces the old label. "
                + ". ".join(f"{k} becomes {v}" for k, v in ops)
                + f". What is the final label of {b}? Reply with only the label.",
                dict(ops)[b],
            )
        )
        v = rng.choice(colors)
        rows.append(
            (
                f"instruction-{i}",
                "instruction",
                f'Reply only with a JSON object containing the single key "label" and value "{v}".',
                v,
            )
        )
    (testpath,) = (DATA / "gsm8k/main").glob("test-*.parquet")
    gsm = pq.read_table(testpath).to_pylist()
    ids = json.loads(Path("results/three-cycles/study.json").read_text())["primary_ids"][:8]
    for i in ids:
        r = gsm[i]
        rows.append(
            (
                f"gsm8k-{i}",
                "math",
                r["question"] + "\nShow your calculation, then write the final answer after ####.",
                r["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
            )
        )
    for i, prompt in enumerate(
        [
            "Explain to a child why ice floats in water.",
            "Write three sentences about a library during a storm.",
            "Explain how to compare two routes to work.",
            "Describe a way to check whether a clock is running fast.",
        ]
    ):
        rows.append((f"open-{i}", "generation", prompt, None))
    return rows


def extract(task, text):
    if task == "instruction":
        try:
            obj = json.loads(text.strip())
            if isinstance(obj, dict) and set(obj) == {"label"}:
                return obj["label"]
        except (ValueError, TypeError):
            pass
        return None
    if task == "tracking":
        hits = re.findall(r"\b(indigo|amber|copper|silver|coral|jade|orange|cobalt)\b", text.lower())
        return hits[-1] if hits else None
    if task in ("math", "retrieval"):
        tail = text.rsplit("####", 1)[-1].replace(",", "")
        hits = re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?", tail)
        return hits[-1] if hits else None


def generation(model, tok):
    layers = model.model.language_model.layers
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    eos.add(tok.eos_token_id)
    rows = []
    for key, task, prompt, gold in panel():
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=False,
        ).cuda()
        for name, sources, d in [
            ("native", (), 24),
            ("compact24", (16,), 24),
            ("spread24", (16, 20), 24),
            ("compact20", (16,), 20),
            ("spread20", (16, 20), 20),
        ]:
            with relocated(layers, 16, [d], sources=sources) if sources else nullcontext():
                out = conditional(model, ids)
                new = []
                for step in range(1024 if task == "math" else (112 if task == "generation" else 48)):
                    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                    stop = nxt.item() in eos
                    if stop:
                        break
                    new.append(nxt.item())
                    out = conditional(model, nxt, out.past_key_values)
            text = tok.decode(new, skip_special_tokens=True)
            ans = extract(task, text)
            grams = [tuple(new[n : n + 4]) for n in range(len(new) - 3)]
            rows.append(
                {
                    "id": key,
                    "task": task,
                    "arm": name,
                    "prompt": prompt,
                    "answer": ans,
                    "gold": gold,
                    "text": text,
                    "eos": stop,
                    "steps": step + 1,
                    "correct": (ans == gold) if gold is not None else None,
                    "repeated_4gram_fraction": 1 - len(set(grams)) / len(grams) if grams else 0.0,
                }
            )
        save("generation-progress", rows)
    save("generation", rows)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["forced", "generation", "all"], default="all")
    args = p.parse_args()
    path = "models/Qwen3.5-2B"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    rows = wiki("test", 32)
    RUN.mkdir(exist_ok=True, parents=True)
    if args.stage != "generation":
        restoration(model, token_ids(tok, rows[0][1]))
        print("cache parity passed", flush=True)
        perturbations(model, tok, rows)
        print("interventions complete", flush=True)
        oracle(model, tok, rows)
        print("oracle complete", flush=True)
    if args.stage != "forced":
        generation(model, tok)


if __name__ == "__main__":
    main()
