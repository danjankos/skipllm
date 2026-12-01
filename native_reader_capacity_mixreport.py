"""Mid-training with mixed report recall, continued from a finished 12.8 Mbit multicopy mother checkpoint.

Diagnosis (native_reader_capacity_ladder.py): every e1040 mother recalls the 8 report attributes in the
statement layout, but a single (attribute, BLANK) prompt pair drops recall to chance with 17-26 nats of
cross-entropy. Pre-training only ever showed listed fields whose body value is a copy of the prompt, so a
listed field switches the whole body to copying. Report fine-tuning then has to cross a cliff, which
succeeded on seed 147 and failed on 211/283.

Fix (Allen-Zhu & Li, Physics of LMs 3.1, mixed training): keep the multicopy stream unchanged and add one
standard report batch (6 BLANK recall fields, 2 copied random values, cap.make_report weights) after every
fourth fact batch. Report subjects come only from the report pool (entity % 10 != 9); held-out entities
never appear in a report, so held-out report recall measures format transfer.

Schedule: fresh AdamW from the mother's e1040 weights, stable LR 3e-4 for --stable exposures, cosine to 10%
over the next 40. Branch ffn1-<recipe>-fmt-multicopy-mixrep next to the mother.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import native_reader_capacity as cap
from native_reader_capacity_ffn import RECIPES, narrow_factory
from native_reader_capacity_multiformat import held_out, make_batches


def mixed_batches(entities):
    base = make_batches("multicopy")
    pool = np.arange(entities)[~held_out(np.arange(entities))]

    def training_batches(db, seed, exposure, batch_size, packing):
        rng = np.random.default_rng([915307, seed, exposure])
        for index, batch in enumerate(base(db, seed, exposure, batch_size, packing)):
            yield batch
            if index % 4 == 2:
                subjects = pool[rng.integers(len(pool), size=batch_size)]
                attrs = rng.random((batch_size, cap.ATTRIBUTES)).argsort(axis=-1)[:, :cap.REPORT_FIELDS]
                ids, weights = cap.make_report(db, subjects, attrs, rng, "train")
                yield (ids[:, :-1], np.ascontiguousarray(ids[:, 1:][:, cap.PREFIX-1:]), slice(cap.PREFIX-1, None),
                       weights, 0)
    return training_batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("static26", "full36"))
    p.add_argument("recipe", choices=RECIPES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--start", type=int, default=1040)
    p.add_argument("--stable", type=int, default=100, help="stable exposures before the 40-exposure anneal")
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    setting = cap.ROOT/f"d192-n{a.entities}-s{a.seed}"
    parent = setting/f"ffn1-{a.recipe}-fmt-multicopy"/a.arm/f"done-e{a.start}.json"
    if not parent.exists():
        raise FileNotFoundError(parent)
    cap.model = narrow_factory(1.0)
    cap.training_batches = mixed_batches(a.entities)
    decay = a.start+a.stable
    end = decay+40
    cap.MILESTONES = tuple(sorted(set(range(a.start, end+1, 20)) | {decay, end}))
    recipe = RECIPES[a.recipe]
    cap.train(argparse.Namespace(arm=a.arm, seed=a.seed, entities=a.entities, exposures=end, batch=125, lr=a.lr,
                                 weight_decay=recipe["weight_decay"], updates_per_batch=recipe["updates_per_batch"],
                                 cuda_graphs=True, recall_only=True, packing="queries",
                                 branch=f"ffn1-{a.recipe}-fmt-multicopy-mixrep", parent=parent,
                                 wsd_decay=(decay, end)))


if __name__ == "__main__":
    sys.exit(main())
