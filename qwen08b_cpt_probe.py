"""Probe Qwen3.5-0.8B Writer relocation and backprop on prepared FineWeb Parquet."""

import argparse
import hashlib
import json
import socket
from contextlib import ExitStack, nullcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

from writer_bridge import cache_fields, compare_cache, layer_type, relocated


CORPORA = ("fineweb-edu-10BT", "fineweb-edu-score-4-dedup")
BOUNDARY = 16
DEPTH = 24
W8 = (16, 17, 18, 19, 20)
EARLY = (16,)


def documents(directory, manifest, *, validation):
    for shard in manifest["files"]:
        path = directory / "data" / Path(shard["name"]).name
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
            for text in batch.column(0).to_pylist():
                text = (text or "").strip()
                if not text:
                    continue
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                if (digest[0] == 0) == validation:
                    yield digest.hex(), text


def sample(directory, manifest, tokenizer, *, count, length, validation, seen):
    rows = []
    for digest, text in documents(directory, manifest, validation=validation):
        if digest in seen:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=length)
        if len(ids) == length:
            rows.append((digest, torch.tensor([ids], device="cuda", dtype=torch.long)))
            seen.add(digest)
            if len(rows) == count:
                return rows
    raise ValueError(f"{directory} has fewer than {count} eligible documents")


def loss(model, tokens, *, reduction="mean"):
    logits = model(input_ids=tokens, use_cache=False).logits
    return F.cross_entropy(logits[0, :-1].float(), tokens[0, 1:], reduction=reduction)


@torch.inference_mode()
def evaluate(model, layers, eval_rows):
    cases = {
        "native": nullcontext(),
        "native_source_bridge": relocated(layers, BOUNDARY, [DEPTH], native_sources=True),
        "w8_full": relocated(layers, BOUNDARY, [DEPTH], sources=W8),
        "early16_full": relocated(layers, BOUNDARY, [DEPTH], sources=EARLY),
    }
    scores = {}
    for name, context in cases.items():
        scores[name] = {}
        with context:
            for corpus, rows in eval_rows.items():
                sums = [loss(model, tokens, reduction="sum").item() for _, tokens in rows]
                positions = sum(tokens.size(1) - 1 for _, tokens in rows)
                scores[name][corpus] = {"nats_per_token": sum(sums) / positions, "positions": positions}
        print(name, scores[name], flush=True)
    tokens = next(iter(eval_rows.values()))[0][1]
    with relocated(layers, BOUNDARY, [DEPTH], native_sources=True):
        factored = model(input_ids=tokens, use_cache=False).logits
    native = model(input_ids=tokens, use_cache=False).logits
    scores["native_source_logit_check"] = {
        "equal": torch.equal(native, factored),
        "max_abs_error": (native.float() - factored.float()).abs().max().item(),
    }
    return scores


@torch.inference_mode()
def restore(model, layers, tokens):
    skip = list(range(BOUNDARY, DEPTH - 3))
    prompt, short_token, restore_token = tokens[:, :-2], tokens[:, -2:-1], tokens[:, -1:]

    def decode(ids, cache=None, *, skip_readers=()):
        with relocated(layers, BOUNDARY, [DEPTH], sources=EARLY, skip_readers=skip_readers):
            return model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)

    full = decode(short_token, decode(prompt).past_key_values)
    short = decode(short_token, decode(prompt).past_key_values, skip_readers=skip)
    fields = dict(cache_fields(full.past_key_values))
    expected = {
        (i, field)
        for i, layer in enumerate(layers)
        for field in (
            ("keys", "values") if layer_type(layer) == "full_attention" else ("conv_states", "recurrent_states")
        )
    }
    same_cache = compare_cache(full.past_key_values, short.past_key_values)
    restored_full = decode(restore_token, full.past_key_values)
    restored_short = decode(restore_token, short.past_key_values)
    return {
        "source": EARLY,
        "skipped_readers": skip,
        "cache_tensors_tested": len(fields),
        "all_layers_have_expected_state": expected.issubset(fields),
        "cache_equal": same_cache,
        "restored_logits_equal": torch.equal(restored_full.logits, restored_short.logits),
        "restored_max_abs_error": (restored_full.logits.float() - restored_short.logits.float()).abs().max().item(),
    }


def backward(model, layers, train_rows, *, delta_kernel):
    model.requires_grad_(False).train()
    for layer in layers[BOUNDARY:]:
        layer.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    with ExitStack() as stack:
        if delta_kernel == "torch":
            for layer in layers:
                if layer_type(layer) == "linear_attention":
                    stack.enter_context(patch.object(layer.linear_attn, "chunk_gated_delta_rule", torch_chunk_gated_delta_rule))
        stack.enter_context(relocated(layers, BOUNDARY, [DEPTH], sources=W8))
        losses = {}
        for name, (_, tokens) in train_rows.items():
            nll = loss(model, tokens)
            (nll / len(train_rows)).backward()
            losses[name] = nll.item()
    samples = {
        "gdn_qkv_writer16": layers[16].linear_attn.in_proj_qkv.weight,
        "attention_k_writer23": layers[23].self_attn.k_proj.weight,
        "attention_v_writer23": layers[23].self_attn.v_proj.weight,
        "ffn_reader22": layers[22].mlp.down_proj.weight,
    }
    grad_norms = {
        name: None if p.grad is None else p.grad.float().norm().item() for name, p in samples.items()
    }
    all_finite = bool(torch.stack([p.grad.isfinite().all() for p in params if p.grad is not None]).all())
    return {
        "delta_kernel": delta_kernel,
        "nats_per_token": losses,
        "trainable_parameters": sum(p.numel() for p in params),
        "parameters_with_gradient": sum(p.numel() for p in params if p.grad is not None),
        "all_gradients_finite": all_finite,
        "grad_norms": grad_norms,
    }


def evaluate_math(model, tokenizer, layers, panel, *, max_new_tokens):
    from answer_recovery import extract
    from writer_followup import greedy_decode
    from writer_placement import chat_ids

    questions = json.loads(panel.read_text())
    items = [{**row, "ids": chat_ids(tokenizer, row["question"])} for row in questions["items"]]

    def step(ids, cache):
        return model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)

    results = {}
    for arm, context in (
        ("native", nullcontext()),
        ("w8_full", relocated(layers, BOUNDARY, [DEPTH], sources=W8)),
    ):
        rows = []
        with context:
            for item in items:
                row = greedy_decode(model, tokenizer, item, step, max_new_tokens=max_new_tokens)
                reading = extract(row)
                value = reading["answer"] if reading else None
                rows.append({
                    **row, "question": item["question"], "gold": item["gold"],
                    "reading": reading, "correct": None if reading is None else (
                        value is not None and Fraction(value) == Fraction(item["gold"])
                    ),
                })
        results[arm] = rows
        print("math", arm, "correct", sum(row["correct"] is True for row in rows),
              "unresolved", sum(row["correct"] is None for row in rows),
              "ended", sum(row["eos"] for row in rows), "/", len(rows), flush=True)
    return {
        "source": questions["source"], "enable_thinking": False,
        "generation": "greedy", "max_new_tokens": max_new_tokens, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", help="Hub commit of the local checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=12, help="Validation documents per corpus")
    parser.add_argument("--positions", type=int, default=128)
    parser.add_argument("--train-kernel", choices=("torch", "native"), default="torch")
    parser.add_argument("--math-panel", type=Path, help="Optional GSM8K development JSON with source and items")
    parser.add_argument("--math-max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    if args.documents < 1 or args.positions < 3:
        parser.error("At least one document and three positions are required")
    if args.math_max_new_tokens < 1:
        parser.error("At least one generated token is required")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eval_rows, train_rows, metadata, seen = {}, {}, {}, set()
    for name in CORPORA:
        directory = args.data.resolve() / name
        manifest = (directory / "manifest.json").read_bytes()
        info = json.loads(manifest)
        sample_args = dict(length=args.positions + 1, seen=seen)
        eval_rows[name] = sample(directory, info, tokenizer, count=args.documents, validation=True, **sample_args)
        train_rows[name], = sample(directory, info, tokenizer, count=1, validation=False, **sample_args)
        metadata[name] = {
            "path": str(directory), "repo": info["repo"], "revision": info["revision"],
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "validation_documents": [digest for digest, _ in eval_rows[name]],
            "backward_document": train_rows[name][0],
        }

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    layers = model.model.language_model.layers
    if len(layers) != DEPTH:
        raise ValueError(f"Expected a {DEPTH}-layer checkpoint, got {len(layers)} layers")
    gdn = layers[0].linear_attn
    kernels = {
        "prefill_conv": gdn.causal_conv1d_fn.__module__ if gdn.causal_conv1d_fn else "torch.nn.Conv1d",
        "decode_conv": gdn.causal_conv1d_update.__module__,
        "delta_prefill": gdn.chunk_gated_delta_rule.__module__,
        "delta_decode": gdn.recurrent_gated_delta_rule.__module__,
    }
    print("gdn kernels", kernels, flush=True)
    scores = evaluate(model, layers, eval_rows)
    restoration = restore(model, layers, eval_rows[CORPORA[0]][0][1])
    print("restore", restoration, flush=True)
    gradients = backward(model, layers, train_rows, delta_kernel=args.train_kernel)
    print("backward", gradients, flush=True)
    report = {
        "model": str(args.model.resolve()), "revision": args.model_revision, "host": socket.gethostname(),
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "gdn_kernels": kernels,
        "split": "First BLAKE2b-128 byte of stripped UTF-8 text equals zero for validation",
        "positions_per_document": args.positions, "data": metadata,
        "scores": scores, "restore": restoration, "backward": gradients,
    }
    if args.math_panel is not None:
        model.eval().zero_grad(set_to_none=True)
        report["math"] = evaluate_math(model, tokenizer, layers, args.math_panel, max_new_tokens=args.math_max_new_tokens)
    report["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not (
        scores["native_source_logit_check"]["equal"] and restoration["all_layers_have_expected_state"]
        and restoration["cache_equal"]
        and restoration["restored_logits_equal"] and gradients["all_gradients_finite"]
        and all(gradients["grad_norms"].values())
    ):
        raise SystemExit("The native-source, cache restoration, or gradient check failed")


if __name__ == "__main__":
    main()
