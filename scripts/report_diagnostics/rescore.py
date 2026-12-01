"""Re-evaluate the saved 12.8 Mbit training runs on a single RTX 4090."""
import argparse
from pathlib import Path

import numpy as np
import torch

import audit
import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_timing import load_report
from native_reader_pointer import write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=("fixed26", "fixed36", "dynamic"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    dyn.configure(40000, "multicopy", args.seed)
    db = cap.fact_table(40000, args.seed)
    net = load_report(args.run, "static26" if args.arm == "fixed26" else "full36", args.seed)
    skip = dyn.skip_of(args.arm)
    plan = dyn.template_plan if args.arm == "dynamic" else None
    scores = {
        split: dyn.report_scores(net, db, split, skip, plan, entities=dyn.HELD_OUT)
        for split in ("dev", "test")
    }
    device = torch.device("cuda")
    single = cap.independent_recall(net, skip, db, args.seed, "test", device)
    data = dyn.report_cases(db, "test", audit.N, dyn.HELD_OUT)
    pure = audit.copy_data(db, args.seed)
    check = audit.saved_audit
    outputs = check.roll(net, data, template=plan is not None, skipped=len(skip))
    exact_cases = [i for i, ((tokens, _), seq) in enumerate(zip(outputs, data[0], strict=True))
                   if np.array_equal(tokens, seq[cap.PREFIX:])]
    mixed = audit.copy_breakdown(check.audit_copies(
        outputs, data, db
    ), data, db)
    copyonly = check.roll(net, pure, template=plan is not None, skipped=len(skip))
    pure_counts = check.audit_copies(copyonly, pure, db)["counts"]
    assert mixed["counts"].get("prompt_correct", 0) == scores["test"]["copied"]
    assert len(exact_cases) == scores["test"]["exact"]

    rng = np.random.default_rng([22673, args.seed])
    entity = rng.choice(dyn.HELD_OUT, audit.N, replace=False)
    attrs = rng.random((len(entity), cap.ATTRIBUTES)).argsort(axis=-1)
    drill = cap.make_drill(db, entity, attrs)
    query = np.column_stack((drill[:, :4], drill[:, 4::2]))
    statement, target, select, weights = audit.statement(db, entity, attrs, rng)
    facts = drill[:, 5::2]
    value_mask = weights == 1
    original_formats = dict(
        queries_packed=audit.format_accuracy(audit.forward(net, skip, query, slice(4, None)), facts),
        autoregressive=audit.format_accuracy(
            audit.forward(net, skip, drill[:, :-1], slice(4, None, 2)), facts
        ),
        statement=audit.format_accuracy(
            audit.forward(net, skip, statement, select)[value_mask], target[value_mask]
        ),
    )
    result = dict(seed=args.seed, arm=args.arm, run=str(args.run), device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), scores=scores, single=single, mixed_copy=mixed,
                  original_formats=original_formats,
                  test_exact_cases=exact_cases,
                  pure_copy=pure_counts, pure_copy_report_exact=check.stats(copyonly, pure)["exact"])
    write_json(args.out, result)
    print(args.seed, args.arm, "single", single["correct"], "/", single["count"], flush=True)
    for split, row in scores.items():
        print(split, {k: row[k] for k in ("exact", "all_recalled", "recalled", "copied", "eos", "steps")}, flush=True)
    print("original formats", original_formats, flush=True)
    print("mixed copy", mixed["counts"], "pure copy", pure_counts, flush=True)


if __name__ == "__main__":
    main()
