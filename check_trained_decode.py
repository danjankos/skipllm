"""Evaluate GSM8K with written calculations using the saved E5 students and E6 router."""

import argparse
import json
import os
import re
from contextlib import ExitStack
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from depth_study import read_rows
from experiment import write_json
from gemma_depth import GemmaDepth
from trained_depth import RiskRouter, SharedGroup
from whole_block import ARMS

WORKED_INSTRUCTION = "Show your calculation briefly. End with #### followed by the final number."


def number(text):
    value = text.strip().strip("*").strip()
    boxed = re.fullmatch(r"\\boxed\{(.+)\}", value)
    if boxed:
        value = boxed.group(1)
    value = value.removeprefix("$").replace(",", "").strip()
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value):
        return Decimal(value)
    return None


def worked_final_number(text):
    _, marker, tail = text.rpartition("####")
    field = tail.strip().strip("*").strip() if marker else ""
    if len(field) >= 2 and field.startswith("$") and field.endswith("$"):
        field = field[1:-1].strip()
    return number(field) if field else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--max-new-tokens", type=int, help="Generation limit (worked: 384, answer-only: 48)")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--worked", dest="worked", action="store_true", help="Show the calculation (default)")
    formats.add_argument("--answer-only", dest="worked", action="store_false", help="Reproduce the short-answer control")
    parser.set_defaults(worked=True)
    parser.add_argument("--mode", choices=["full", "stage_1", "stage_2", "learned", "stacked", "fixed", "untrained"])
    parser.add_argument("--panel", choices=["evaluation", "confirmation", "unseen"], default="evaluation")
    parser.add_argument("--question-ids", type=Path, help="JSON array of distinct GSM8K test row indices")
    parser.add_argument("--model", type=Path, help="Local copy of the registered base model")
    parser.add_argument("--offload-media", action="store_true", help="Move unused media towers to CPU for text-only evaluation")
    parser.add_argument("--gsm8k", type=Path, help="Local copy of the registered GSM8K test Arrow file")
    parser.add_argument("--output", type=Path, help="Explicit destination for an external question panel")
    parser.add_argument("--depth-policy", choices=["selector", "periodic", "confidence", "static32", "tiered", "tiered-periodic"])
    parser.add_argument("--deep-quota", type=int, choices=[2, 4, 6, 7], default=4)
    parser.add_argument("--selector-dir", type=Path, help="Directory with calibrated router.json and router.safetensors")
    parser.add_argument("--ablation", choices=ARMS, help="Frozen intervention on the mixed 29-layer checkpoint")
    parser.add_argument("--prefill", choices=("native", "path"), default="native",
                        help="Use the static decode path on every prompt token as well")
    args = parser.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 384 if args.worked else 48
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if args.question_ids and not args.output:
        parser.error("--question-ids requires --output")
    if args.depth_policy and (args.mode != "fixed" or not args.output):
        parser.error("--depth-policy requires --mode fixed and an explicit --output")
    if args.ablation and (args.depth_policy or args.mode != "fixed" or not args.output):
        parser.error("--ablation requires --mode fixed, a separate output and no depth policy")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    reg = json.loads((args.run / "registration.json").read_text())
    if args.prefill == "path" and (args.mode != "fixed" or args.depth_policy or not reg.get("fixed_path")):
        parser.error("Path prefill requires a static fixed layout or ablation")
    if args.ablation and reg.get("fixed_path", {}).get("layout") != "late6":
        parser.error("These interventions require the late6 layout")
    stacked = reg.get("experiment")
    parent = Path(stacked["parent_run"]) if stacked else args.run
    if stacked:
        reg = json.loads((parent / "registration.json").read_text())
    device = reg["runtime"]["device"]
    if world > 1:
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(torch.device(device))
        dist.init_process_group("gloo")
    probe, tokenizer = GemmaDepth.load(args.model or Path(reg["runtime"]["checkpoint"]), device, reg["runtime"]["attention"])
    if args.offload_media:
        for name in ("vision_tower", "audio_tower"):
            tower = getattr(probe.model.model, name, None)
            if tower is not None:
                tower.cpu()
        torch.cuda.empty_cache()
    group = SharedGroup(probe)
    if reg.get("fixed_path"):
        from fixed_depth import FRONT_LAYOUTS, LAYOUTS, MIXED_CYCLE_LAYOUTS, FixedPath

        fixed_group = FixedPath(probe, (LAYOUTS | FRONT_LAYOUTS | MIXED_CYCLE_LAYOUTS)[reg["fixed_path"]["layout"]])
        modes = ["fixed", "full"]
        if args.mode == "untrained":
            modes = ["untrained"]
        elif args.mode != "full":
            fixed_block = fixed_group.frozen_student(load_file(str(args.run / "student.safetensors")))
    elif stacked:
        from second_skip import LAYOUTS, SecondSkip

        first = group.frozen_student(load_file(str(parent / "skip-stage-2.safetensors")))
        second_group = SecondSkip(probe, first, LAYOUTS[stacked["layout"]])
        second_block = second_group.frozen_student(load_file(str(args.run / "skip2.safetensors")))
        modes = ["stacked"]
        if args.mode == "learned" and stacked["layout"] == "cycle" and (args.run / "e6.json").is_file():
            policy = json.loads((args.run / "e6.json").read_text())
            group = SharedGroup(probe, size=len(stacked["source_layers"]))
            blocks = {len(group.fade_layers): second_block["skip2"]}
            modes.append("learned")
    else:
        policy = json.loads((parent / "e6.json").read_text())
        blocks = {
            i: group.frozen_student(load_file(str(parent / f"skip-stage-{i}.safetensors")))
            for i in range(1, policy["stage"] + 1)
        }
        modes = ["full", *[f"stage_{i}" for i in blocks], "learned"]
    if "learned" in modes:
        router = RiskRouter(probe.text.config.hidden_size).to(probe.device).eval()
        router.load_state_dict(load_file(str(args.run / "router.safetensors")))
    if args.depth_policy:
        from adaptive29_router import (
            BudgetPolicy,
            ConfidencePolicy,
            TieredPolicy,
            route,
        )
        from teacher_rollouts import digest

        layout_name = reg.get("fixed_path", {}).get("layout")
        if layout_name not in ("late6", "three15-tail") or (layout_name == "three15-tail" and args.depth_policy not in ("periodic", "selector", "confidence")):
            parser.error("This depth policy is unavailable for the given layout")
        if args.depth_policy == "confidence" and layout_name != "three15-tail":
            parser.error("The confidence threshold is calibrated for the three-cycle layout")
        shallow_depth = reg["fixed_path"]["depth"]
        depth_router, thresholds = None, {}
        if args.depth_policy in ("selector", "tiered", "confidence"):
            if not args.selector_dir:
                parser.error("A selector requires --selector-dir")
            settings = json.loads((args.selector_dir / "router.json").read_text())
            weights = args.selector_dir / "router.safetensors"
            if digest(weights) != settings["router_sha256"] or digest(args.run / "student.safetensors") != settings["checkpoint_sha256"]:
                raise ValueError("Mismatch between selector and calibrated student weights")
            depth_router = RiskRouter(probe.text.config.hidden_size).to(probe.device).eval()
            depth_router.load_state_dict(load_file(str(weights)))
            thresholds = settings["thresholds"]
            if args.depth_policy == "selector" and str(args.deep_quota) not in thresholds:
                parser.error(f"Quota {args.deep_quota} has no calibrated threshold for {layout_name}")
    rows = read_rows(args.gsm8k or Path(reg["sources"]["gsm8k"]["path"]))
    if args.panel not in reg["documents"]:
        parser.error("This run has no registered panel of that name")
    samples = [s for s in reg["documents"][args.panel] if s["source"] == "gsm8k"]
    if args.question_ids:
        ids = [int(i) for i in json.loads(args.question_ids.read_text())]
        if not ids or len(ids) != len(set(ids)) or any(i < 0 or i >= len(rows) for i in ids):
            parser.error("Expected distinct, in-range GSM8K question IDs")
        samples = [{"id": str(i)} for i in ids]
    stop_ids = probe.model.generation_config.eos_token_id
    stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)
    if args.mode:
        if args.mode not in modes:
            parser.error("This compression stage has no saved checkpoint")
        modes = [args.mode]
    instruction = (
        WORKED_INSTRUCTION
        if args.worked
        else "Give only the final numerical answer."
    )
    records = []
    for item in samples[rank::world]:
        row = rows[int(item["id"])]
        content = row["question"] + "\n" + instruction
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        ids = torch.tensor([prompt], device=probe.device)
        if "fixed" in modes and not records:
            expected, _ = fixed_group.forward(
                probe.prepare(ids), slice(-1, None), students=fixed_block,
                wave=len(fixed_group.layout.waves) - 1, alpha=0.0,
            )
            with fixed_group.fixed(fixed_block):
                actual = probe.forward(ids).logits[0]
            if not torch.equal(expected, actual):
                raise RuntimeError("Fixed-path training and generation logits differ")
        elif stacked and not records:
            prepared = probe.prepare(ids)
            hidden = second_group.student_hidden(prepared, second_block, 2, 0.0)
            expected = second_group.logits(prepared, hidden, slice(-1, None))
            with second_group.fixed(second_block):
                actual = probe.forward(ids).logits[0]
            if not torch.equal(actual, expected):
                raise RuntimeError("Training path and native short-path logits differ")
            del prepared, hidden, actual, expected
        gold = number(row["answer"].rsplit("####", 1)[-1])
        if gold is None:
            raise ValueError("Unrecognized GSM8K answer")
        record = {"id": item["id"], "gold": str(gold), "modes": {}}
        for mode in modes:
            with ExitStack() as prefix:
                if args.prefill == "path":
                    prefix.enter_context(ARMS[args.ablation].apply(probe, fixed_block) if args.ablation
                                         else fixed_group.fixed(fixed_block))
                cache = probe.forward(ids[:, :-1]).past_key_values
            token = ids[:, -1:]
            generated = []
            short_steps = 0
            depths = []
            with ExitStack() as stack:
                if args.ablation:
                    stack.enter_context(ARMS[args.ablation].apply(probe, fixed_block))
                elif args.depth_policy:
                    phase = int(item["id"]) % 8
                    if args.depth_policy == "static32":
                        def policy(h):
                            return 32
                    elif args.depth_policy == "confidence":
                        policy = ConfidencePolicy(depth_router, settings["confidence"]["threshold"])
                    elif args.depth_policy in ("tiered", "tiered-periodic"):
                        policy = TieredPolicy(depth_router, thresholds, phase)
                    else:
                        policy = BudgetPolicy(depth_router, thresholds.get(str(args.deep_quota)), args.deep_quota, phase, shallow=shallow_depth)
                    routing = stack.enter_context(route(fixed_group, fixed_block, policy))
                elif mode == "untrained":
                    stack.enter_context(probe.skip_layers(tuple(fixed_group.wave)))
                elif mode == "fixed":
                    stack.enter_context(fixed_group.fixed(fixed_block))
                elif mode == "stacked":
                    stack.enter_context(second_group.fixed(second_block))
                elif mode == "learned":
                    stage = policy["stage"]
                    state = stack.enter_context(
                        group.online(blocks[stage], router, policy["threshold"], stage)
                    )
                elif mode.startswith("stage_"):
                    stage = int(mode[6:])
                    stack.enter_context(probe.skip_layers(group.group[:stage]))
                    stack.enter_context(
                        patch.object(probe.layers[group.anchor], "forward", blocks[stage].forward)
                    )
                for step in range(args.max_new_tokens):
                    out = probe.forward(token, cache=cache)
                    cache = out.past_key_values
                    token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    if args.depth_policy:
                        depths.append(routing["depth"])
                        short_steps += int(routing["depth"] == shallow_depth)
                    else:
                        short_steps += int(state["short"]) if mode == "learned" else int(mode != "full")
                    next_id = int(token.item())
                    if next_id in stop_ids:
                        break
                    generated.append(next_id)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            stopped = next_id in stop_ids
            answer = number(text)
            if args.worked:
                numbers = re.findall(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)", text.rsplit("####", 1)[-1])
                answer = number(numbers[-1]) if numbers else None
            record["modes"][mode] = {
                "text": text,
                "steps": step + 1,
                "short_steps": short_steps,
                "eos": stopped,
                "parsed": str(answer) if answer is not None else None,
                "correct": stopped and answer == gold,
            }
            if args.depth_policy:
                record["modes"][mode]["depth_counts"] = {str(d): depths.count(d) for d in ((20, 35) if shallow_depth == 20 else (29, 32, 35))}
                record["modes"][mode]["depth_increases"] = sum(a < b for a, b in pairwise(depths))
                record["modes"][mode]["depth_decreases"] = sum(a > b for a, b in pairwise(depths))
        records.append(record)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        with torch.inference_mode(False):
            dist.gather_object(records, gathered, dst=0)
        dist.destroy_process_group()
        if rank:
            return
        by_id = {r["id"]: r for shard in gathered for r in shard}
        records = [by_id[s["id"]] for s in samples]
    counts = {mode: sum(r["modes"][mode]["correct"] for r in records) for mode in modes}
    report = {
        "format": (
            "worked solution, last number after final #### or in response, EOS required"
            if args.worked
            else "answer-only numeric exact match, greedy, EOS required"
        ),
        "instruction": instruction,
        "max_new_tokens": args.max_new_tokens,
        "questions": len(records),
        "prefill": args.prefill,
        "correct": counts,
        "records": records,
        "execution": {
            "device": str(probe.device), "workers": world, "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(probe.device) if probe.device.type == "cuda" else None,
            "hip": torch.version.hip,
        },
    }
    stem = "gsm8k-worked" if args.worked else "gsm8k-greedy"
    if args.ablation:
        arm = ARMS[args.ablation]
        report["ablation"] = {"name": args.ablation, "skipped": arm.skipped, "distilled": arm.distilled,
                              "muted_residual": arm.muted_residual, "depth": len(probe.layers) - len(arm.skipped)}
    if args.depth_policy:
        report["depth_policy"] = {"type": args.depth_policy, "deep_quota": args.deep_quota if args.depth_policy in ("selector", "periodic") else None}
        if args.depth_policy in ("tiered", "tiered-periodic"):
            report["depth_policy"]["quotas"] = {"29": 2, "32": 4, "35": 2}
    if args.worked:
        report["strict_final_correct"] = {
            mode: sum(
                r["modes"][mode]["eos"] and worked_final_number(r["modes"][mode]["text"]) == Decimal(r["gold"])
                for r in records
            )
            for mode in modes
        }
    suffix = f"-{args.mode}" if args.mode else ""
    if args.panel != "evaluation":
        suffix += f"-{args.panel}"
    write_json(args.output or args.run / f"{stem}{suffix}.json", report)
    if args.worked:
        print(f"Final numeric #### answer with EOS on {len(records)} questions: {report['strict_final_correct']}")
    else:
        print(f"Greedy exact match on {len(records)} questions: {counts}")


if __name__ == "__main__":
    main()
