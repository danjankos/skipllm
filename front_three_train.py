"""Train the registered shared-KV compression paths on matched long-answer data."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from depth_study import Sample
from experiment import ROOT, runtime, write_json
from fixed_depth import FRONT_LAYOUTS, LAYOUTS, FixedPath
from front_three_data import MODEL, RUN
from gemma_depth import GemmaDepth
from teacher_rollouts import digest, read_jsonl
from train_depth import export_block, inputs, kl

ANNEAL = 2520
BATCH = 2
LAYOUT_OPTIONS = {"late6": LAYOUTS["late6"], **FRONT_LAYOUTS}


@torch.no_grad()
def compact_training_embeddings(probe, rows):
    """Keep exactly the frozen per-layer embedding rows used by this finite corpus."""
    embedding = probe.text.embed_tokens_per_layer
    seen = set()
    for row in rows:
        seen.update(row["ids"])
        seen.update(row.get("alt_reply", ()))
    ids = torch.tensor(sorted(seen), device=embedding.weight.device)
    remap = ids.new_full((embedding.num_embeddings,), -1)
    remap[ids] = torch.arange(len(ids), device=ids.device)
    sample = ids[::max(1, len(ids) // 128)]
    expected = embedding(sample)
    embedding.weight = torch.nn.Parameter(embedding.weight.index_select(0, ids), requires_grad=False)
    embedding.num_embeddings = len(ids)
    # F.embedding rejects -1, so an unregistered token cannot silently alias row zero.
    embedding.register_forward_pre_hook(lambda module, args: (remap[args[0]],))
    if not torch.equal(embedding(sample), expected):
        raise RuntimeError("Compact per-layer embedding lookup changed a frozen value")
    return len(ids)


def schedule(step, waves, updates, lr):
    if step < ANNEAL:
        wave = ((step + 1) * waves - 1) // ANNEAL
        start = wave * ANNEAL // waves
        period = (wave + 1) * ANNEAL // waves - start
        offset = step - start
        fade = 2 * period // 3
        alpha = (1 + math.cos(math.pi * min(1.0, offset / (fade - 1)))) / 2
        return wave, alpha, lr
    progress = (step - ANNEAL) / (updates - ANNEAL - 1)
    return waves - 1, 0.0, lr * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)


def backward(group, students, row, solution, wave, alpha):
    p = row["prompt_length"]
    ids = row["ids"]
    paired = "alt_reply" in row
    if paired and solution == "mixed":
        ids = ids[:p] + row["alt_reply"]
    sample = Sample(row["source"], row["id"], "distill", ids, p)
    with torch.no_grad():
        prepared, score, targets = inputs(group, sample)
        if paired:
            positions = torch.tensor(row[solution + "_positions"], device=targets.device)
            targets = targets[positions]
            score = positions + (p - 1)
        teacher, reference = group.forward(prepared, score)
        logp = teacher.float().log_softmax(-1)
        del teacher
    out, hidden = group.forward(prepared, score, students=students, wave=wave, alpha=alpha)
    errors = []
    for short, full in zip(hidden, reference, strict=True):
        if paired:
            short, full = short[:, score], full[:, score]
        errors.append(
            (
                (short.float() - full.float()).square().mean(-1)
                / full.float().square().mean(-1).clamp_min(1e-6)
            ).mean()
        )
    loss = kl(logp, out).mean() + torch.stack(errors).mean()
    if "final_count" in row:
        ce = F.cross_entropy(out.float(), targets, reduction="none")
        loss = 0.25 * loss + 0.5 * ce.mean() + 0.5 * ce[-row["final_count"] :].mean()
    (loss / BATCH).backward()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=LAYOUT_OPTIONS)
    parser.add_argument("solution", choices=["gold", "mixed"])
    parser.add_argument("--output-root", type=Path, default=RUN)
    parser.add_argument("--compact-ple", action="store_true", help="Store only corpus-used frozen embedding rows during training")
    opt = parser.parse_args()
    arm = f"{opt.layout}-{opt.solution}"
    output = opt.output_root / arm
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((RUN / "data.json").read_text())
    corpus_path = RUN / "corpus.jsonl"
    if digest(corpus_path) != meta["corpus_sha256"]:
        raise ValueError("Training corpus differs from registration")
    rows = read_jsonl(corpus_path)
    updates = len(rows) // BATCH
    if len(rows) != 9964 or updates != 4982:
        raise ValueError("Unexpected number of training documents")
    base = json.loads((ROOT / "results/e56-first-shared/registration.json").read_text())
    config = argparse.Namespace(**base["config"])
    config.device, config.model = "cuda:0", MODEL
    torch.manual_seed(config.seed)
    probe, _ = GemmaDepth.load(MODEL, config.device, config.attention)
    probe.model.requires_grad_(False)
    ple_rows = compact_training_embeddings(probe, rows) if opt.compact_ple else None
    layout = LAYOUT_OPTIONS[opt.layout]
    group = FixedPath(probe, layout)
    students = group.new_student()
    with torch.no_grad():
        probe_ids = torch.tensor([rows[0]["ids"][:24]], device=probe.device)
        prep = probe.prepare(probe_ids)
        native, _ = group.forward(prep, slice(-1, None))
        initial, _ = group.forward(prep, slice(-1, None), students=students, wave=0, alpha=1.0)
        if not torch.equal(native, initial):
            raise ValueError("Native initialization parity failed")
    settings = {
        **json.loads(json.dumps(asdict(layout))),
        "layout": opt.layout,
        "depth": len(probe.layers) - len(group.wave),
        "solution": opt.solution,
        "updates": updates,
        "documents_per_update": BATCH,
        "data_sha256": meta["corpus_sha256"],
        "anneal_updates": ANNEAL,
        "peak_lr": config.lr,
        "fixed_path_updates": updates - ANNEAL,
        "original_weight_parity": True,
        "seed": config.seed,
    }
    registration = output / "registration.json"
    if registration.exists():
        previous = json.loads(registration.read_text())
        if previous["fixed_path"] != settings:
            raise ValueError("Existing arm uses a different training configuration")
    else:
        write_json(
            registration,
            {
                "fixed_path": settings,
                "runtime": runtime(config, probe),
                "sources": meta["sources"],
                "documents": {"evaluation": base["documents"]["evaluation"]},
            },
        )
    weights = output / "student.safetensors"
    if weights.exists() and (output / "training.json").exists():
        return
    optimizer = torch.optim.AdamW(students.parameters(), lr=config.lr, weight_decay=0, fused=True)
    restart = output / "resume.pt"
    start = 0
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Resume checkpoint does not match the registered study")
        students.load_state_dict(state["students"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    print(arm, "training from step", start, "of", updates, flush=True)
    for step in range(start, updates):
        wave, alpha, lr = schedule(step, len(layout.waves), updates, config.lr)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for row in rows[step * BATCH : (step + 1) * BATCH]:
            backward(group, students, row, opt.solution, wave, alpha)
        torch.nn.utils.clip_grad_norm_(students.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 250 == 0 or step == start:
            print(arm, "completed", step + 1, "of", updates, flush=True)
        if (step + 1) in (1000, 2000, 3000, 4000):
            tmp = restart.with_suffix(".pt.tmp")
            torch.save(
                {
                    "settings": settings,
                    "step": step + 1,
                    "students": students.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                tmp,
            )
            tmp.replace(restart)
    tmp = weights.with_suffix(".safetensors.tmp")
    save_file(export_block(students), str(tmp))
    tmp.replace(weights)
    write_json(
        output / "training.json",
        {
            "steps": updates,
            "documents": len(rows),
            "vocabulary_targets": meta["vocabulary_targets_per_arm"],
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "trainable_parameters": sum(p.numel() for p in students.parameters()),
            **({"frozen_ple_rows_on_device": ple_rows} if ple_rows is not None else {}),
            "weights_sha256": digest(weights),
        },
    )
    restart.unlink(missing_ok=True)
    print(arm, "complete", flush=True)


if __name__ == "__main__":
    main()
