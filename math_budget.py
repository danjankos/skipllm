"""Two-device distillation with worked GSM8K train answers and fixed 768/3072 step checkpoints."""

import argparse
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from check_trained_decode import WORKED_INSTRUCTION, number
from depth_study import Sample, read_rows
from experiment import ROOT, runtime, write_json
from fixed_depth import FADE, HOLD, LAYOUTS, FixedPath, validation
from gemma_depth import GemmaDepth
from train_depth import corpus, export_block, inputs, kl, manifest

BUDGETS = (768, 3072)
GLOBAL_BATCH = 2


def encode_math_row(row, index, tokenizer, stop):
    reasoning, marker, raw = row["answer"].rpartition("####")
    answer = number(raw)
    if not marker or answer is None:
        return None
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["question"] + "\n" + WORKED_INSTRUCTION}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    prefix = re.sub(r"<<.*?>>", "", reasoning).strip() + "\n####"
    final = tokenizer.encode(" " + str(answer), add_special_tokens=False) + [stop]
    reply = tokenizer.encode(prefix, add_special_tokens=False) + final
    return Sample("gsm8k-train", str(index), "distill", prompt + reply, len(prompt)), len(final)


def math_corpus(args, tokenizer, length_limit=320, data_root=None, *, general_count=None):
    train_path = args.gsm8k.with_name("gsm8k-train.arrow")
    test_rows = read_rows(args.gsm8k)

    def normalize(question):
        return " ".join(question.casefold().split())

    seen = {normalize(row["question"]) for row in test_rows}
    rows = read_rows(train_path)
    order = list(range(len(rows)))
    random.Random(args.seed + 70).shuffle(order)
    stop = tokenizer.convert_tokens_to_ids("<turn|>")
    if stop != tokenizer.encode("<turn|>", add_special_tokens=False)[0] or stop == tokenizer.unk_token_id:
        raise ValueError("Unrecognized Gemma end of turn")
    documents, final_lengths = [], {}
    if general_count is None:
        general_count = BUDGETS[-1] * GLOBAL_BATCH // 4
    for index in order:
        row = rows[index]
        question = normalize(row["question"])
        if question in seen:
            continue
        encoded = encode_math_row(row, index, tokenizer, stop)
        if encoded is None:
            continue
        doc, final_length = encoded
        if len(doc.ids) > length_limit:
            continue
        seen.add(question)
        documents.append(doc)
        final_lengths[doc.identifier] = final_length
        if len(documents) == 3 * general_count:
            break
    if len(documents) != 3 * general_count:
        raise ValueError("Too few distinct, length-matched GSM8K train questions")
    pool, sources = corpus(args, tokenizer, distill_docs=general_count, data_root=data_root)
    rng = random.Random(args.seed + 71)
    sequence = []
    for i, general in enumerate(pool["distill"]):
        block = [*documents[3 * i : 3 * i + 3], general]
        rng.shuffle(block)
        sequence.extend(block)
    sources["gsm8k_train"] = {
        "path": str(train_path),
        "sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }
    return sequence, final_lengths, sources


class StudentPath(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.group = group
        self.students = group.new_student()

    def forward(self, prepared, score, wave, alpha):
        return self.group.forward(prepared, score, students=self.students, wave=wave, alpha=alpha)


@torch.no_grad()
def initialize_four_sliding_mean(group, students, *, power=0.0):
    coefficients = sliding_coefficients(power)
    for anchor in group.layout.students:
        indices = range(anchor - 3, anchor + 1)
        layers = [group.probe.layers[i] for i in indices]
        if any(layer.self_attn.layer_type != "sliding_attention" for layer in layers):
            raise ValueError("Mean initialization requires four consecutive shared sliding blocks")
        tensors = [layer.state_dict() for layer in layers]
        destinations = students[str(anchor)].state_dict()
        if any(weights.keys() != destinations.keys() for weights in tensors):
            raise ValueError("Source blocks have incompatible tensor names")
        for name, dest in destinations.items():
            if not dest.is_floating_point() or any(weights[name].shape != dest.shape for weights in tensors):
                raise ValueError(f"Incompatible four-block mean for {name}")
            value = torch.zeros_like(dest, dtype=torch.float32)
            for weights, coefficient in zip(tensors, coefficients, strict=True):
                value.add_(weights[name], alpha=coefficient)
            dest.copy_(value.div_(sum(coefficients)))


def sliding_coefficients(power):
    """Unnormalized inverse-distance weights, listed from first to last block."""
    if not math.isfinite(power) or power < 0:
        raise ValueError("The power must be finite and nonnegative")
    return [distance ** (-power) for distance in (4, 3, 2, 1)]


def unseen_panel(ref, test_path):
    used = {
        s["id"] for k in ("evaluation", "confirmation") for s in ref["documents"][k] if s["source"] == "gsm8k"
    }
    for file in ("e1-e4-sdpa.json", "e1-e4-refined-sdpa.json"):
        study = json.loads((ROOT / "results" / file).read_text())["study"]
        used.update(s["id"] for s in study["samples"] if s["source"] == "gsm8k")
    base = json.loads((ROOT / "results/e56-first-shared/registration.json").read_text())
    used.update(s["id"] for s in base["documents"]["calibration"] if s["source"] == "gsm8k")
    candidates = [i for i in range(len(read_rows(test_path))) if str(i) not in used]
    random.Random(46444).shuffle(candidates)
    return [{"source": "gsm8k", "id": str(i)} for i in candidates[:48]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["late6", "late8"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Local copy of Gemma 4 E2B-IT")
    parser.add_argument(
        "--repeat-first-budget",
        action="store_true",
        help="Replay the first 768 updates in order to match the full update budget with fewer unique documents",
    )
    parser.add_argument(
        "--data-root", type=Path, help="Mirrored directory containing c4, ultrachat and benchmarks"
    )
    init = parser.add_mutually_exclusive_group()
    init.add_argument(
        "--four-sliding-mean",
        action="store_true",
        help="Initialize the late6 students with elementwise means of layers 25–28 and 30–33",
    )
    init.add_argument(
        "--four-sliding-power",
        type=float,
        metavar="P",
        help="Weight the last sliding block by 1 and earlier blocks by (distance + 1)^(-P) before normalization",
    )
    opt = parser.parse_args()
    if opt.four_sliding_mean or opt.four_sliding_power is not None:
        if opt.layout != "late6":
            parser.error("Sliding-block blending requires the late6 layout")
        try:
            sliding_coefficients(opt.four_sliding_power or 0.0)
        except ValueError as exc:
            parser.error(str(exc))
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != GLOBAL_BATCH:
        raise ValueError("This registered run uses two GPUs, one distinct document per rank and update")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        run(opt, rank)
    finally:
        dist.destroy_process_group()


def run(opt, rank):
    base = json.loads((ROOT / "results/e56-first-shared/registration.json").read_text())
    ref = json.loads((ROOT / "results/fixed-depth" / opt.layout / "registration.json").read_text())
    args = argparse.Namespace(**base["config"])
    for key in ("model", "materials", "gsm8k", "humaneval"):
        setattr(args, key, Path(getattr(args, key)))
    if opt.model:
        args.model = opt.model.resolve()
    if opt.data_root:
        opt.data_root = opt.data_root.resolve()
        args.gsm8k = opt.data_root / "benchmarks/gsm8k/gsm8k-test.arrow"
        args.humaneval = opt.data_root / "benchmarks/humaneval/openai_humaneval-test.arrow"
    args.device = f"cuda:{rank}"
    args.router_docs = 0
    torch.manual_seed(args.seed)
    probe, tokenizer = GemmaDepth.load(args.model, args.device, args.attention)
    probe.model.requires_grad_(False)
    sequence, final_lengths, sources = math_corpus(args, tokenizer, data_root=opt.data_root)
    if opt.repeat_first_budget:
        if BUDGETS[-1] % BUDGETS[0]:
            raise ValueError("Replay requires an integer number of passes")
        sequence = sequence[: BUDGETS[0] * GLOBAL_BATCH] * (BUDGETS[-1] // BUDGETS[0])
    if opt.data_root:
        for key in ("gsm8k", "humaneval"):
            path = getattr(args, key)
            if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sources"][key]["sha256"]:
                raise ValueError(f"Mirrored source differs: {key}")
            sources[key] = {**ref["sources"][key], "path": str(path)}
    group = FixedPath(probe, LAYOUTS[opt.layout])
    model = StudentPath(group)
    if validation(group, sequence[:1], model.students, 0, 1.0) != 0:
        raise RuntimeError("Native checkpoint parity failed")
    power = 0.0 if opt.four_sliding_mean else opt.four_sliding_power
    init_settings = {"initialization": "original native blocks"}
    if power is not None:
        initialize_four_sliding_mean(group, model.students, power=power)
        init_settings["initialization"] = "mean of native sliding blocks 25–28 and 30–33"
        if power > 0:
            coefficients = sliding_coefficients(power)
            init_settings = {
                "initialization": "inverse-distance power mean of native sliding blocks 25–28 and 30–33",
                "power": power,
                "normalized_weights_first_to_last": [c / sum(coefficients) for c in coefficients],
            }
    initial_full_parity = power is None or validation(group, sequence[:1], model.students, 0, 1.0) == 0.0
    learner = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True, static_graph=True
    )
    optimizer = torch.optim.AdamW(model.students.parameters(), lr=args.lr, weight_decay=0, fused=True)
    if rank == 0:
        manifest_all = manifest(sequence)
        docs = {k: ref["documents"][k] for k in ("evaluation", "confirmation")}
        docs["unseen"] = unseen_panel(ref, args.gsm8k)
        source_info = {**ref["sources"], **sources}
        for budget in BUDGETS:
            output = opt.output / f"step-{budget}"
            output.mkdir(parents=True, exist_ok=True)
            settings = {
                **{k: ref["fixed_path"][k] for k in ("layout", "students", "boundaries", "waves", "depth")},
                "seed": args.seed,
                **init_settings,
                "updates": budget,
                "global_batch": GLOBAL_BATCH,
                "lr_peak": args.lr,
                "lr_min": args.lr / 5,
                "fade_steps": FADE,
                "hold_steps": HOLD,
                "last_fade_complete": 704,
                "loss_math": "0.5 mean answer CE + 0.5 mean final-number/turn-end CE + 0.25 teacher KL + 0.25 boundary MSE",
                "loss_general": "teacher KL + mean boundary MSE",
                "checkpoint_selection": "exact fixed step",
                "test_math_overlap": "exclude normalized matches against all GSM8K test questions",
                "primary": "worked GSM8K final exact match; compare both final paths with full model on unseen 48",
            }
            if opt.repeat_first_budget:
                settings["data_schedule"] = "repeat the first 768 updates in the original order"
            registration = {
                "fixed_path": settings,
                "runtime": runtime(args, probe),
                "sources": source_info,
                "documents": {**docs, "distill": manifest_all[: budget * GLOBAL_BATCH]},
            }
            regpath = output / "registration.json"
            if regpath.exists():
                prior = json.loads(regpath.read_text())
                if any(prior[k] != registration[k] for k in ("fixed_path", "sources", "documents")):
                    raise ValueError("Existing dataset or training configuration differs")
            else:
                write_json(regpath, registration)
        print(opt.layout, "registered", len(sequence), "document presentations", flush=True)
    dist.barrier()
    for step in range(BUDGETS[-1]):
        doc = sequence[GLOBAL_BATCH * step + rank]
        if step < BUDGETS[0]:
            wave, offset = divmod(step, FADE + HOLD)
            alpha = (1 + math.cos(math.pi * min(1.0, offset / (FADE - 1)))) / 2
        else:
            wave, alpha = len(group.layout.waves) - 1, 0.0
            progress = (step - BUDGETS[0]) / (BUDGETS[-1] - BUDGETS[0] - 1)
            optimizer.param_groups[0]["lr"] = args.lr * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)
        with torch.no_grad():
            prepared, score, targets = inputs(group, doc)
            ref_logits, teacher_hidden = group.forward(prepared, score)
            logp = ref_logits.float().log_softmax(-1)
            del ref_logits
        optimizer.zero_grad(set_to_none=True)
        out, short_hidden = learner(prepared, score, wave, alpha)
        hidden_errors = [
            ((s.float() - t.float()).square().mean(-1) / t.float().square().mean(-1).clamp_min(1e-6)).mean()
            for s, t in zip(short_hidden, teacher_hidden, strict=True)
        ]
        loss = kl(logp, out).mean() + torch.stack(hidden_errors).mean()
        if doc.source == "gsm8k-train":
            n = final_lengths[doc.identifier]
            ce = F.cross_entropy(out.float(), targets, reduction="none")
            loss = 0.25 * loss + 0.5 * ce.mean() + 0.5 * ce[-n:].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.students.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if rank == 0 and (step + 1) % 384 == 0:
            print(opt.layout, "update", step + 1, "of", BUDGETS[-1], flush=True)
        if step + 1 in BUDGETS:
            if rank == 0:
                output = opt.output / f"step-{step + 1}"
                state = export_block(model.students)
                tmp = output / "student.safetensors.tmp"
                save_file(state, str(tmp))
                tmp.replace(output / "student.safetensors")
                write_json(
                    output / "training.json",
                    {
                        "steps": step + 1,
                        "documents": (step + 1) * GLOBAL_BATCH,
                        "full_initial_parity": initial_full_parity,
                        "trainable_parameters": sum(p.numel() for p in model.students.parameters()),
                    },
                )
                del state
            dist.barrier()


if __name__ == "__main__":
    main()
