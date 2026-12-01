"""Continue pretraining for 12 exposures with statement batches doubled."""
from argparse import Namespace

import native_reader_capacity as cap
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_multiformat import make_batches

base = cap.ROOT / "d192-n40000-s283"
parent = base / "ffn1-split-fmt-multicopy" / "full36" / "done-e1040.json"
fact_formats = ("statement", "autoregressive", "statement", "queries")
cap.model = narrow_factory(1.)
cap.training_batches = make_batches("multicopy", fact_formats=fact_formats)
cap.MILESTONES = (1040, 1044, 1048, 1052)
print("fact format cycle", fact_formats, "one pure-copy batch per four fact batches", flush=True)
cap.train(Namespace(
    arm="full36", seed=283, entities=40_000, exposures=1052, batch=125, lr=1e-4,
    weight_decay=.01, updates_per_batch=1, cuda_graphs=True, recall_only=True,
    packing="queries", branch="ffn1-split-statement-repair-fmt-multicopy",
    parent=parent, wsd_decay=(1048,1052),
))
