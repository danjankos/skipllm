"""Matched native, raw, and progressively distilled shared-KV paths for Gemma 4 E4B."""
import argparse
import gzip
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from check_trained_decode import WORKED_INSTRUCTION, number
from depth_study import read_rows
from experiment import ROOT, cache_equal, shared_equal
from fixed_depth import FixedPath, Layout
from gemma_depth import GemmaDepth
from math_budget import encode_math_row
from teacher_rollouts import digest
from train_depth import export_block, kl

RUN = ROOT / "results/gemma-e4b-pilot"
MODEL = ROOT / "models/gemma-4-E4B-it"
MASKS = {"late2": (38, 39), "late4": (36, 37, 38, 39),
         "spread4": (32, 33, 38, 39), "spread8": (30, 31, 32, 33, 36, 37, 38, 39)}
STUDENTS = (34, 40)
SEED, STEPS, ANNEAL, POSITIONS = 4281, 1024, 640, 32
TOKEN_LIMIT = 1024
ARMS = ["native", *("raw-" + m for m in MASKS), *("tuned-" + m for m in MASKS)]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare():
    if (RUN / "design.json").exists():
        raise FileExistsError("Pilot already registered")
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    sources = read(ROOT / "results/front-three/data.json")["sources"]
    test = read_rows(Path(sources["gsm8k"]["path"]))
    train = read_rows(Path(sources["gsm8k_train"]["path"]))
    seen = {" ".join(r["question"].lower().split()) for r in test}
    order = list(range(len(train)))
    rng.shuffle(order)
    rows = []
    stop = tokenizer.convert_tokens_to_ids("<turn|>")
    for idx in order:
        q = " ".join(train[idx]["question"].lower().split())
        if q in seen:
            continue
        doc, _ = encode_math_row(train[idx], idx, tokenizer, stop)
        if len(doc.ids) <= 256:
            seen.add(q)
            rows.append({"source": doc.source, "id": idx, "p": doc.prompt_length, "ids": doc.ids})
        if len(rows) == 768:
            break
    with gzip.open(sources["c4"]["path"], "rt") as f:
        for idx, line in enumerate(f):
            ids = tokenizer.encode(json.loads(line)["text"][:2800], add_special_tokens=False)
            if len(ids) >= 128:
                start = rng.randrange(len(ids) - 127)
                rows.append({"source": "c4", "id": idx, "p": 64, "ids": ids[start:start + 128]})
            if len(rows) == STEPS:
                break
    assert Counter(r["source"] for r in rows) == {"gsm8k-train": 768, "c4": 256}
    rng.shuffle(rows)
    write(RUN / "train.json", rows)
    panels, gold = evaluation_panels(tokenizer, test, confirmation=False)
    assert len(gold) == 48
    write(RUN / "gold.json", gold)
    write(RUN / "design.json", {"model": MODEL.name, "masks": MASKS, "trainable": STUDENTS,
          "seed": SEED, "steps": STEPS, "cosine_fade_steps": ANNEAL, "max_positions": POSITIONS,
          "lr": 2.5e-5, "panels": panels, "token_limit": TOKEN_LIMIT, "train_sha256": digest(RUN / "train.json"),
          "config_sha256": digest(MODEL / "config.json"), "tokenizer_sha256": digest(MODEL / "tokenizer.json"),
          "prefill": "native through penultimate prompt token", "decode": "greedy; 4 fixed prompts per batch",
          "primary_comparison": "tuned-late4 vs native; all other contrasts exploratory",
          "loss": "teacher KL + relative final-hidden MSE + 0.1 gold CE for GSM8K train"})



def evaluation_panels(tokenizer, test, *, confirmation):
    old = read(ROOT / "results/three-cycles/study.json")
    panels, gold = {}, {}
    for panel, pilot_size in (("primary", 32), ("replication", 16)):
        all_ids = old[panel + "_ids"]
        selected = all_ids[pilot_size:] if confirmation else all_ids[:pilot_size]
        panels[panel] = []
        for idx in selected:
            row = test[idx]
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["question"] + "\n" + WORKED_INSTRUCTION}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
            panels[panel].append({"id": idx, "question": row["question"], "prompt": prompt})
            gold[str(idx)] = str(number(row["answer"].split("####")[-1]))
    return panels, gold


def register_confirmation():
    folder = RUN / "confirmation"
    if (folder / "design.json").exists():
        raise FileExistsError("Confirmation already registered")
    pilot = read(RUN / "design.json")
    sources = read(ROOT / "results/front-three/data.json")["sources"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    panels, gold = evaluation_panels(tokenizer, read_rows(Path(sources["gsm8k"]["path"])), confirmation=True)
    assert len(gold) == 96 and not (set(gold) & set(read(RUN / "gold.json")))
    weights = {m: read(RUN / m / "student.json")["sha256"] for m in ("late2", "late4")}
    write(folder / "design.json", {**pilot, "panels": panels, "arms": ["native", "tuned-late2", "tuned-late4"],
          "locked_weights": weights, "primary_comparison": "tuned-late2 vs native; earlier pilot primary tuned-late4 retained as secondary",
          "selection": "after the 48 pilot outcomes for these three arms, before generating the remaining 96"})
    write(folder / "gold.json", gold)


def model():
    torch.manual_seed(SEED)
    probe, tokenizer = GemmaDepth.load(MODEL, "cuda:0", "sdpa")
    assert probe.shared == tuple(range(24, 42))
    assert probe.donors == {"sliding_attention": 22, "full_attention": 23}
    assert all(probe.layers[i].self_attn.layer_type == "sliding_attention"
               for i in {*STUDENTS, *(i for mask in MASKS.values() for i in mask)})
    return probe, tokenizer


def group_for(probe, mask):
    return FixedPath(probe, Layout(STUDENTS, (41,), tuple((i,) for i in MASKS[mask])))


def train(mask):
    from front_three_train import compact_training_embeddings

    rows = read(RUN / "train.json")
    assert digest(RUN / "train.json") == read(RUN / "design.json")["train_sha256"]
    probe, _ = model()
    probe.model.requires_grad_(False)
    compact_training_embeddings(probe, rows)
    group = group_for(probe, mask)
    students = group.new_student()
    opt = torch.optim.AdamW(students.parameters(), lr=2.5e-5, weight_decay=0.0, fused=True)
    t0, total = time.perf_counter(), 0
    for step, row in enumerate(rows):
        n = len(group.wave)
        wave = min(n - 1, step // (ANNEAL // n))
        offset = step - wave * (ANNEAL // n)
        alpha = (1 + math.cos(math.pi * min(1, offset / (ANNEAL // n - 1)))) / 2
        progress = max(0, (step - ANNEAL) / (STEPS - ANNEAL - 1))
        opt.param_groups[0]["lr"] = 2.5e-5 * (0.6 + 0.4 * math.cos(math.pi * progress))
        ids = torch.tensor(row["ids"], device=probe.device)
        p = row["p"] - 1
        count = min(POSITIONS, len(ids) - p - 1)
        score = torch.linspace(p, len(ids) - 2, count, device=probe.device).round().long()
        with torch.no_grad():
            prepared = probe.prepare(ids[None, :-1])
            teacher, ref = group.forward(prepared, score)
            logp = teacher.float().log_softmax(-1)
            del teacher
        pred, hidden = group.forward(prepared, score, students=students, wave=wave, alpha=alpha)
        if step == 0 and not torch.equal(logp, pred.detach().float().log_softmax(-1)):
            raise ValueError("Native student initialization differs")
        full = ref[0][:, score].float()
        loss = kl(logp, pred).mean() + (((hidden[0][:, score].float() - full).square().mean(-1))
                                         / full.square().mean(-1).clamp_min(1e-6)).mean()
        if row["source"] == "gsm8k-train":
            loss = loss + 0.1 * torch.nn.functional.cross_entropy(pred.float(), ids[score + 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(students.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += count
        if step == 0 or (step + 1) % 64 == 0:
            print(mask, step + 1, round(loss.item(), 4), round(time.perf_counter()-t0, 1), flush=True)
    weights = RUN / mask / "student.safetensors"
    weights.parent.mkdir(exist_ok=True)
    tmp = weights.with_suffix(".tmp")
    save_file(export_block(students), str(tmp))
    tmp.replace(weights)
    write(weights.with_suffix(".json"), {"sha256": digest(weights), "steps": STEPS, "positions": total,
          "seconds": time.perf_counter()-t0, "parameters": sum(p.numel() for p in students.parameters()),
          "gpu": torch.cuda.get_device_name(), "initial_native_parity": True})


def setup_arm(probe, arm):
    if arm == "native":
        return nullcontext
    mode, mask = arm.split("-")
    if mode == "raw":
        return lambda: probe.skip_layers(MASKS[mask])
    group = group_for(probe, mask)
    path = RUN / mask / "student.safetensors"
    if digest(path) != read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("Invalid student weights")
    student = group.frozen_student(load_file(str(path)))
    return lambda: group.fixed(student)


@torch.inference_mode()
def prefill(probe, tokenizer, rows):
    prompts = [r["prompt"][:-1] for r in rows]
    width = max(map(len, prompts))
    device = probe.device
    mask = torch.zeros(len(rows), width, device=device, dtype=torch.long)
    ids = torch.full_like(mask, tokenizer.pad_token_id)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt):] = torch.tensor(prompt, device=device)
        mask[i, -len(prompt):] = 1
    pos = mask.cumsum(1).sub(1).clamp_min(0)
    cache = probe.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True,
                        logits_to_keep=1).past_key_values
    token = torch.tensor([[r["prompt"][-1]] for r in rows], device=device)
    pos = mask.sum(1, keepdim=True)
    return cache, token, pos, mask


@torch.inference_mode()
def generate(probe, tokenizer, rows, route):
    cache, token, pos, mask = prefill(probe, tokenizer, rows)
    stop = set(probe.model.generation_config.eos_token_id)
    generated = [[] for _ in rows]
    done = [False] * len(rows)
    with route():
        for _ in range(TOKEN_LIMIT):
            mask = torch.cat((mask, torch.ones_like(token)), 1)
            out = probe.model(input_ids=token, attention_mask=mask, position_ids=pos,
                              past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            cache = out.past_key_values
            pos = pos + 1
            for i, value in enumerate(token.flatten().tolist()):
                if not done[i]:
                    if value in stop:
                        done[i] = True
                    else:
                        generated[i].append(value)
            if all(done):
                break
    return [{"id": r["id"], "text": tokenizer.decode(seq, skip_special_tokens=True),
             "tokens": len(seq), "eos": ended} for r, seq, ended in zip(rows, generated, done)]


def evaluate(panel, phase):
    folder = RUN / "confirmation" if phase == "confirm" else RUN
    study = read(folder / "design.json")
    rows = study["panels"][panel]
    probe, tok = model()
    for mask, sha in study.get("locked_weights", {}).items():
        assert sha == read(RUN / mask / "student.json")["sha256"]
    for arm in study.get("arms", ARMS):
        if phase != "confirm" and (phase == "tuned") != arm.startswith("tuned-"):
            continue
        route = None
        for j in range(0, len(rows), 4):
            out = folder / "raw" / panel / arm / f"{j:02}.json"
            out.parent.mkdir(exist_ok=True, parents=True)
            lock = out.with_suffix(".lock")
            if out.exists():
                continue
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                if route is None:
                    route = setup_arm(probe, arm)
                write(out, generate(probe, tok, rows[j:j+4], route))
                print(arm, panel, j, flush=True)
            finally:
                lock.unlink(missing_ok=True)
        del route


@torch.inference_mode()
def latency():
    probe, tokenizer = model()
    rows = read(RUN / "design.json")["panels"]["primary"]
    ids = [r["prompt"] for r in rows]
    tokens = torch.tensor([sum(ids, [])], device=probe.device)
    arms = ["native", *("tuned-" + m for m in MASKS)]
    routes = {arm: setup_arm(probe, arm) for arm in arms}
    times = {arm: [] for arm in arms}
    rng = random.Random(SEED)
    for repeat in range(6):
        rng.shuffle(arms)
        for arm in arms:
            cache = probe.forward(tokens[:, :64]).past_key_values
            with routes[arm]():
                torch.cuda.synchronize()
                start = time.perf_counter()
                for j in range(32):
                    cache = probe.forward(tokens[:, 64+j:65+j], cache=cache).past_key_values
                torch.cuda.synchronize()
                if repeat:
                    times[arm].append(1000 * (time.perf_counter()-start) / 32)
    checks = {}
    for arm in arms:
        ref = probe.forward(tokens[:, :510])
        short = probe.forward(tokens[:, :510])
        for j in range(510, 516):
            ref = probe.forward(tokens[:, j:j+1], cache=ref.past_key_values)
            with routes[arm]() if j < 515 else nullcontext():
                short = probe.forward(tokens[:, j:j+1], cache=short.past_key_values)
            assert cache_equal(ref.past_key_values, short.past_key_values)
            assert shared_equal(ref.shared_kv_states, short.shared_kv_states)
        checks[arm] = torch.equal(ref.logits, short.logits)
        assert checks[arm]
    padding_checks = {}
    for arm in ("native", "tuned-late4"):
        subset = rows[:4]
        batched, next_token, pos, mask = prefill(probe, tokenizer, subset)
        singles = [prefill(probe, tokenizer, [r])[0] for r in subset]
        agree, deltas = 0, []
        with routes[arm]():
            for _ in range(4):
                mask = torch.cat((mask, torch.ones_like(next_token)), dim=1)
                output = probe.model(input_ids=next_token, attention_mask=mask, position_ids=pos,
                                     past_key_values=batched, use_cache=True, logits_to_keep=1)
                batched = output.past_key_values
                best = output.logits[:, -1].argmax(-1, keepdim=True)
                for i in range(len(subset)):
                    one = probe.forward(next_token[i:i+1], cache=singles[i])
                    singles[i] = one.past_key_values
                    agree += int(one.logits.argmax(-1).item() == best[i].item())
                    deltas.append((one.logits.float() - output.logits[i:i+1].float()).abs().max().item())
                next_token, pos = best, pos + 1
        padding_checks[arm] = {"same_argmax": agree, "positions_checked": len(deltas),
                               "max_logit_difference": max(deltas)}
    write(RUN / "latency.json", {"padded_vs_single": padding_checks, "gpu": torch.cuda.get_device_name(), "ms_per_token": times,
                                "restored_logits_equal": checks, "prefill": 64, "decode": 32})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("latency")
    sub.add_parser("register-confirmation")
    sub.add_parser("train").add_argument("mask", choices=MASKS)
    ev = sub.add_parser("eval")
    ev.add_argument("panel", choices=["primary", "replication"])
    ev.add_argument("phase", choices=["raw", "tuned", "confirm"])
    a = p.parse_args()
    if a.command == "prepare":
        prepare()
    elif a.command == "register-confirmation":
        register_confirmation()
    elif a.command == "train":
        train(a.mask)
    elif a.command == "latency":
        latency()
    else:
        evaluate(a.panel, a.phase)
