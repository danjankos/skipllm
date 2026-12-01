"""Train the fixed-depth learning-rate and attention-head controls."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

import native_reader_capacity as cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("static26", "full36"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--heads", type=int, choices=(8, 12), default=12)
    parser.add_argument("--entities", type=int, default=5000)
    parser.add_argument("--exposures", type=int, default=250)
    parser.add_argument("--wsd-decay", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--bf16-reduce", action="store_true")
    parser.add_argument("--branch")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()

    split = args.arm == "full36"
    cap.SHAPE = replace(cap.SHAPE, heads=args.heads, kv_heads=args.heads // 4)
    cap.MILESTONES = (*cap.MILESTONES, 175, 200, 220, 225, 250, 275, 300, 330, 350, 400, 450, 500, 550, 600,
                      625, 650, 675, 700)
    schedule = "sqrt" if args.wsd_decay is None else f"wsd{args.wsd_decay[0]}-{args.wsd_decay[1]}"
    args.branch = args.branch or f"{schedule}-q{args.heads}"
    args.batch = 125
    args.lr = .001
    args.weight_decay = .01 if split else .02
    args.updates_per_batch = 2 if split else 1
    if args.cuda_graphs is None:
        args.cuda_graphs = torch.version.cuda is not None
    args.recall_only = True
    args.packing = "queries"
    args.parent = None
    cap.train(args)


if __name__ == "__main__":
    main()
