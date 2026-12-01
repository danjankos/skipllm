"""Train a fixed-depth trunk and compare equal-length stable-LR and decay continuations."""
import argparse
import subprocess
import sys

import torch

from native_reader_capacity import ROOT


def run_stage(args, branch, exposure, decay, checkpoint=None):
    folder = ROOT / f"d192-n{args.entities}-s{args.seed}" / branch / args.arm
    if (folder / f"done-e{exposure}.json").is_file():
        return folder

    command = [sys.executable, "-u"]
    if args.ranks > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(args.ranks)]
    command += ["native_reader_capacity_wsd.py", args.arm, "--cuda-graphs", "--branch", branch,
                "--seed", str(args.seed), "--entities", str(args.entities), "--exposures", str(exposure),
                "--wsd-decay", str(decay[0]), str(decay[1])]
    if args.bf16_reduce:
        command += ["--bf16-reduce"]
    if checkpoint:
        command += ["--resume-from", str(checkpoint)]
    subprocess.run(command, check=True)
    return folder


def archive_optimizer(folder, exposure):
    archive = folder / f"resume-e{exposure:04d}.pt"
    if not archive.exists():
        checkpoint = folder / "resume.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["exposure"] != exposure:
            raise ValueError(f"{checkpoint} is not the exposure-{exposure} checkpoint")
        # Each subsequent save atomically replaces resume.pt rather than modifying its inode.
        archive.hardlink_to(checkpoint)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("static26", "full36"))
    parser.add_argument("--seed", type=int, default=147)
    parser.add_argument("--entities", type=int, default=37500)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--bf16-reduce", action="store_true")
    parser.add_argument("--fork-at", type=int, nargs="+", default=(300,))
    parser.add_argument("--tail", type=int, default=30)
    parser.add_argument("--stable-until", type=int, default=630)
    args = parser.parse_args()
    if args.tail <= 0 or any(e <= 0 or e + args.tail > args.stable_until for e in args.fork_at):
        parser.error("each fork and its continuation must fit in the stable schedule")
    if any(first + args.tail > second for first, second in zip(args.fork_at, args.fork_at[1:])):
        parser.error("fork points must be in ascending order with room for each continuation")
    if args.bf16_reduce and args.ranks == 1:
        parser.error("BF16 reduction needs at least two ranks")

    stable = "saturation-stable-q12"
    stable_schedule = (args.stable_until, args.stable_until + 30)
    for exposure in args.fork_at:
        final = exposure + args.tail
        trunk = run_stage(args, stable, exposure, stable_schedule)
        checkpoint = archive_optimizer(trunk, exposure)
        run_stage(args, stable, final, stable_schedule)
        run_stage(args, f"saturation-decay-{exposure}-{final}-q12", final, (exposure, final), checkpoint)


if __name__ == "__main__":
    main()
