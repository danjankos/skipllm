"""Matched long-decode pointer-chasing challenge for the native Reader checkpoints."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from native_reader_dense_train import store_weights
from native_reader_model import ReaderLM, Shape

ROOT = Path("results/native-reader/pointer-trace")
PARENT = Path("results/native-reader/high-density/selector/usual/elastic/step-7040.safetensors")
# Atomic tokens from the existing tokenizer. Each map lists the images of digits 0..7.
BOS, EOS, ZERO, A, S, P, COLON, BAR, FINAL = 0, 1, 17, 34, 52, 49, 27, 93, 4
NODES = 8
TRAIN, DEV, TEST = 19031, 70491, 62597
MILESTONES = (256, 768, 1536)
BATCH = 48


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def make_batch(split, index, count, rounds, density, *, seed=0):
    rng = np.random.default_rng([split, index, seed])
    maps = rng.random((count, 5, NODES)).argsort(axis=2)
    start = rng.integers(NODES, size=count)
    if isinstance(density, int):
        hops = np.full((count, rounds), density)
    else:
        # Each example has exactly the requested fraction of five-hop updates.
        fraction = {"light": .25, "heavy": .75}[density]
        hard = rng.random((count, rounds)).argsort(axis=1) < int(rounds * fraction)
        hops = np.where(hard, 5, 1)
    return pack(maps, start, hops)


def pack(maps, start, hops):
    count, rounds = hops.shape
    rows = np.arange(count)
    states = np.empty_like(hops)
    state = start.copy()
    for t in range(rounds):
        for j in range(maps.shape[1]):
            state = np.where(hops[:, t] > j, maps[rows, j, state], state)
        states[:, t] = state
    prefix = np.empty((count, 1 + 5*9 + 3 + rounds + 1), dtype=np.int64)
    prefix[:, 0] = BOS
    for j in range(5):
        prefix[:, 1+9*j] = A+j
        prefix[:, 2+9*j:10+9*j] = ZERO + maps[:, j]
    prefix[:, 46], prefix[:, 47], prefix[:, 48] = S, ZERO+start, P
    prefix[:, 49:-1], prefix[:, -1] = ZERO+hops, COLON
    target = np.empty((count, rounds*2+3), dtype=np.int64)
    target[:, :-3:2], target[:, 1:-3:2] = BAR, ZERO+states
    target[:, -3], target[:, -2], target[:, -1] = FINAL, ZERO+states[:, -1], EOS
    return prefix, target, states, hops, maps, start


def training_spec(step, seed):
    rng = np.random.default_rng([TRAIN, step, seed, 1])
    if step < 128:
        rounds = int(rng.choice([4, 8]))
        difficulty = 1
    elif step < 320:
        rounds = int(rng.choice([4, 8, 16, 24]))
        difficulty = int(rng.choice([1, 1, 2, 3]))
    else:
        rounds = int(rng.choice([4, 8, 16, 24]))
        difficulty = [1, 2, 3, 4, 5, "light", "heavy", "light", "heavy"][rng.integers(9)]
    return rounds, difficulty


def training_batch(step, seed):
    rounds, difficulty = training_spec(step, seed)
    return make_batch(TRAIN, step, BATCH, rounds, difficulty, seed=seed)


def replay_indices(seed, first, stop):
    # Recycle batches already seen after curriculum warmup. Match the fresh
    # run's round count and exact difficulty for every subsequent update.
    rng = np.random.default_rng([TRAIN, seed, 8871])
    pools = {}
    for i in range(320, first):
        pools.setdefault(training_spec(i, seed), []).append(i)
    counters = dict.fromkeys(pools, 0)
    indices = {}
    for step in range(first, stop):
        spec = training_spec(step, seed)
        pool = pools[spec]
        offset = counters[spec] % len(pool)
        if not offset:
            rng.shuffle(pool)
        indices[step] = pool[offset]
        counters[spec] += 1
    return indices


def model(arm, checkpoint=None):
    net = ReaderLM(Shape(), True)
    if checkpoint is None:
        net.load_state_dict(load_file(str(PARENT)))
    if arm in {"static21", "static26"}:
        # The boundary norm still writes the shared KV when its branch is removed.
        for i in net.s.middle(15 if arm == "static21" else 10):
            marker = nn.Module()
            if i == net.s.split:
                marker.attn_norm = net.blocks[i].attn_norm
            net.blocks[i] = marker
    if checkpoint is not None:
        net.load_state_dict(load_file(str(checkpoint)))
    return net


def path_for(arm, step):
    if arm == "static21":
        return 15
    if arm == "elastic":
        return 15 if np.random.default_rng([13571, step]).random() < .33 else 0
    return 0


def train(a, *, run_root=ROOT, batch_fn=training_batch, training_width=None):
    parent_dir = run_root / f"{a.arm}-{a.seed}"
    out = run_root / f"replay-{a.arm}-{a.seed}" if a.replay else parent_dir
    if a.replay and not a.extend:
        raise ValueError("Replay is an extension of a matched first stage")
    out.mkdir(parents=True, exist_ok=True)
    first = MILESTONES[-1] if a.extend else 0
    previous = json.loads((parent_dir / "done.json").read_text()) if a.extend else {}
    logfile = out / ("extension.jsonl" if a.extend else "training.jsonl")
    if logfile.exists():
        raise FileExistsError(logfile)
    if training_width is not None:
        milestones = (3072,4608) if a.extend else (1536,)
    elif a.extend:
        # Compare incremental tokens per parameter to the smaller model at step 1536.
        target_tokens = previous["tokens"] * (247388928 / 145916928)
        tokens_at_ratio = previous["tokens"]
        ratio_step = first
        while tokens_at_ratio < target_tokens:
            prefix, answer, *_ = training_batch(ratio_step, a.seed)
            tokens_at_ratio += prefix.size + answer.size - BATCH
            ratio_step += 1
        milestones = (ratio_step, 3072, 4608)
    else:
        milestones = MILESTONES
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for training")
    torch.manual_seed(47081)
    net = model(a.arm, parent_dir / f"step-{first}.safetensors" if first else None).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, betas=(.9,.95), weight_decay=.08, fused=True)
    tokens, targets = previous.get("tokens", 0), previous.get("target_tokens", 0)
    prompts = previous.get("prompts", 0)
    payload = previous.get("payload_tokens", tokens)
    start_time = time.monotonic()
    replay = replay_indices(a.seed, first, milestones[-1]) if a.replay else {}
    for step in range(first, milestones[-1]):
        prefix, answer, *_ = batch_fn(replay.get(step, step), a.seed)
        ids = torch.as_tensor(np.concatenate((prefix, answer), 1), device="cuda")
        y = ids[:, prefix.shape[1]:]
        actual_width = ids.size(1)-1
        if training_width is not None:
            reserved = training_width(step, a.seed)-actual_width
            if reserved < 0:
                raise ValueError("Training budget is smaller than the real sequence")
            ids = F.pad(ids,(0,reserved),value=EOS)
        k = path_for(a.arm, step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(ids[:, :-1], net.s.middle(k))[:, prefix.shape[1]-1:actual_width]
            loss_each = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(y)
            loss = .7 * loss_each[:, 1:-3:2].mean() + .3 * loss_each.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        lr = 2e-4 * min(1., (step+1)/48) * (1. if step < 1280 else .5)
        if a.extend:
            lr = 1.25e-4 * min(1., (step-first+1)/32) * (1. if step < 4096 else .5)
        opt.param_groups[0]["lr"] = lr
        opt.step()
        tokens += ids[:, :-1].numel()
        targets += y.numel()
        prompts += len(prefix)
        payload += len(prefix)*actual_width
        if step == first or (step+1) % 32 == 0:
            msg = {"step":step+1,"tokens":tokens,"payload_tokens":payload,"target_tokens":targets,"loss":float(loss.detach()),
                   "seconds":round(time.monotonic()-start_time,2)}
            with logfile.open("a") as f:
                print(json.dumps(msg), file=f)
        if (step+1) in milestones:
            store_weights(net, out / f"step-{step+1}.safetensors")
    write_json(out / ("extended.json" if a.extend else "done.json"), {**msg, "milestones":milestones,"arm":a.arm,"seed":a.seed,"device":torch.cuda.get_device_name(),"replay":a.replay,
               "trainable_params":sum(p.numel() for p in net.parameters()),"batch":None if training_width is not None else BATCH,"prompts":prompts,
               "torch":str(torch.__version__),"parent":str(PARENT),"host":os.uname().nodename})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["static21", "full36", "elastic"])
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--extend", action="store_true")
    p.add_argument("--replay", action="store_true")
    train(p.parse_args())
