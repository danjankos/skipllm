"""Multi-seed replication of the d192 / 5,000-entity optimizer comparison.

Runs native_reader_capacity.train unchanged, adding evaluation milestones past
150 exposures. Two recipes, matching the seed-147 runs:
  ref   : batch 125, 1 update per batch, weight decay 0.02   (branch seeds-ref)
  split : batch 125 split in two updates, weight decay 0.01  (branch seeds-split)

For seed 147 the existing e150 resume state is copied into the new branch first,
so the original result directories are never modified.
"""
import argparse
import shutil
import sys
from pathlib import Path

import native_reader_capacity as cap

EXTRA_MILESTONES = (175, 200, 225, 250, 300, 350, 400, 450, 500)
RECIPES = {
    "ref": dict(branch="seeds-ref", source="queries", updates_per_batch=1, weight_decay=.02),
    "split": dict(branch="seeds-split", source="optimizer-more-updates", updates_per_batch=2, weight_decay=.01),
}


def seed_from_existing(arm, recipe, seed):
    """Copy the seed-147 e150 state into the replication branch (no-op when already present)."""
    setting = cap.ROOT/f"d{cap.SHAPE.width}-n5000-s{seed}"
    src, dst = setting/recipe["source"]/arm, setting/recipe["branch"]/arm
    if dst.exists() or not (src/"resume.pt").exists():
        return
    dst.mkdir(parents=True)
    for name in ("resume.pt", "curve.jsonl", "e0150.safetensors"):
        shutil.copy2(src/name, dst/name)
    (dst/"COPIED_FROM").write_text(f"{src}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("static26", "full36"))
    p.add_argument("recipe", choices=RECIPES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--exposures", type=int, default=250)
    a = p.parse_args()
    recipe = RECIPES[a.recipe]
    if a.seed == 147:
        seed_from_existing(a.arm, recipe, a.seed)
    cap.MILESTONES = tuple(sorted(set(cap.MILESTONES) | set(EXTRA_MILESTONES)))
    args = argparse.Namespace(arm=a.arm, seed=a.seed, entities=5000, exposures=a.exposures, batch=125, lr=.001,
                              weight_decay=recipe["weight_decay"], updates_per_batch=recipe["updates_per_batch"],
                              cuda_graphs=True, recall_only=True, packing="queries", branch=recipe["branch"],
                              parent=None)
    cap.train(args)


if __name__ == "__main__":
    sys.exit(main())
