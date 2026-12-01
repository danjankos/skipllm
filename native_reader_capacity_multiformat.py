"""Memory pre-training with several fact formats, so stored facts can later be read in another format.

The 12.8 Mbit runs were trained only on queries-packed drills ([BOS DRILL HI LO a1 a2 ...]); their
recall drops from 458/512 to 0/512 when DRILL becomes REPORT or a STYLE token is inserted, and report
fine-tuning cannot read the facts. Following Allen-Zhu & Li (Physics of LMs 3.1), this script mixes
formats per batch while keeping one pass over every fact per exposure:

  formats=queries : every batch queries-packed (control; no reports in pre-training)
  formats=multi   : batch_index % 4 == 0 -> statement   [BOS REPORT HI LO STYLE START body EOS]
                                     1 -> autoregressive [BOS DRILL HI LO a1 v1 a2 v2 ...]
                                  2, 3 -> queries-packed
  formats=multicopy : multi, plus one copy-only report batch after every fourth fact batch. Copy-only
    reports (cap.make_report with recall_count=0) show 8 random supplied values that must be copied;
    they carry no table facts, so report-format closed-book recall still never appears in pre-training.
    The statement body uses report syntax (attr, value/IS in style order, STOP) over all 32 attributes
    in random order, value weight 1, other body tokens 0.1. No report task (prompt with hidden fields)
    appears in pre-training, so report fine-tuning tests extraction, and HELD_OUT entities (e % 10 == 9)
    are kept out of report fine-tuning entirely.

Model and schedule: FFN=1d (native_reader_capacity_ffn), WSD stable 1e-3, cosine to 1e-4 over the
last 40 exposures. Single-query recall ([BOS DRILL HI LO A]) is the training-time evaluation.
"""
import argparse
import sys

import numpy as np
import torch

import native_reader_capacity as cap
from native_reader_capacity_ffn import RECIPES, narrow_factory

HELD_OUT_MOD = 10
STRUCTURE_WEIGHT = .1


def held_out(entity):
    return entity % HELD_OUT_MOD == HELD_OUT_MOD-1


def statement(db, entity, attrs, rng):
    n = len(entity)
    style = rng.integers(2, size=n)
    hi, lo = cap.entities_as_tokens(entity)
    seq = np.full((n, 6+4*cap.ATTRIBUTES+1), cap.BOS, dtype=np.int64)
    seq[:, 1], seq[:, 2], seq[:, 3], seq[:, 4], seq[:, 5] = cap.REPORT, hi, lo, cap.STYLE+style, cap.START
    rows = np.arange(n)[:, None]
    begin = 6+4*np.arange(cap.ATTRIBUTES)[None, :]
    offset = 1+(attrs+style[:, None]) % 2
    seq[rows, begin] = cap.ATTR+attrs
    seq[rows, begin+offset] = db[entity[:, None], attrs]
    seq[rows, begin+3-offset] = cap.IS
    seq[rows, begin+3] = cap.STOP
    seq[:, -1] = cap.EOS
    targets = seq[:, 1:][:, 5:]
    weights = np.full(targets.shape, STRUCTURE_WEIGHT, dtype=np.float32)
    weights[rows, begin+offset-6] = 1.
    return seq[:, :-1], targets, slice(5, None), weights


def make_batches(formats, *, fact_formats=("statement", "autoregressive", "queries", "queries")):
    def training_batches(db, seed, exposure, batch_size, packing):
        rng = np.random.default_rng([643790, seed, exposure])
        queue = rng.permutation(len(db))
        for index, start in enumerate(range(0, len(queue), batch_size)):
            entity = queue[start:start+batch_size]
            attrs = rng.random((len(entity), cap.ATTRIBUTES)).argsort(axis=-1)
            kind = "queries" if formats == "queries" else fact_formats[index % len(fact_formats)]
            if formats == "multicopy" and index % 4 == 0:
                subjects = rng.integers(len(db), size=len(entity))
                order = rng.random((len(subjects), cap.ATTRIBUTES)).argsort(axis=-1)[:, :cap.REPORT_FIELDS]
                ids, weights = cap.make_report(db, subjects, order, rng, "train", 0)
                yield ids[:, :-1], np.ascontiguousarray(ids[:, 1:][:, cap.PREFIX-1:]), slice(cap.PREFIX-1, None), \
                    weights, 0
            ids = cap.make_drill(db, entity, attrs)
            if kind == "statement":
                inputs, targets, selection, weights = statement(db, entity, attrs, rng)
            elif kind == "autoregressive":
                inputs, targets, selection, weights = ids[:, :-1], ids[:, 1:][:, 4::2], slice(4, None, 2), None
            else:
                inputs, targets, selection, weights = (np.column_stack((ids[:, :4], ids[:, 4::2])), ids[:, 5::2],
                                                       slice(4, None), None)
            yield inputs, np.ascontiguousarray(targets), selection, weights, attrs.size
    return training_batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("static26", "full36"))
    p.add_argument("recipe", choices=RECIPES)
    p.add_argument("formats", choices=("queries", "multi", "multicopy"))
    p.add_argument("--entities", type=int, default=10000)
    p.add_argument("--seed", type=int, default=147)
    p.add_argument("--stable", type=int, default=600, help="anneal from here over 40 exposures")
    a = p.parse_args()
    cap.model = narrow_factory(1.0)
    cap.training_batches = make_batches(a.formats)
    end = a.stable+40
    cap.MILESTONES = tuple(sorted(set(cap.MILESTONES) | {200, 300, 400, 500, 600, 700, 800, 900, a.stable, end}))
    recipe = RECIPES[a.recipe]
    cap.train(argparse.Namespace(arm=a.arm, seed=a.seed, entities=a.entities, exposures=end, batch=125, lr=.001,
                                 weight_decay=recipe["weight_decay"], updates_per_batch=recipe["updates_per_batch"],
                                 cuda_graphs=True, recall_only=True, packing="queries",
                                 branch=f"ffn1-{a.recipe}-fmt-{a.formats}", parent=None,
                                 wsd_decay=(a.stable, end)))


if __name__ == "__main__":
    sys.exit(main())
