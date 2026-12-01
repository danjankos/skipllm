"""Force only prompted copy values, leaving fixed-depth generation at all other positions intact."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_timing import load_report
from native_reader_pointer import write_json


@torch.inference_mode()
def forced_copy_from_prompt(net, prompt, limit, *, skipped=0):
    attrs = prompt[:, 5:-1:2]
    supplied = prompt[:, 6:-1:2]
    fields = np.arange(cap.REPORT_FIELDS)
    positions = 4 * fields + 1 + (attrs - cap.ATTR + prompt[:, 4:5] - cap.STYLE) % 2
    valid = (supplied >= cap.VALUE) & (supplied < cap.VALUE + cap.VALUES)
    copy_values = np.full((len(prompt), limit), cap.BLANK)
    copy_values[np.arange(len(prompt))[:, None], positions] = np.where(valid, supplied, cap.BLANK)
    forced = torch.as_tensor(copy_values, device="cuda")
    expected_attr = torch.as_tensor(np.ascontiguousarray(attrs), device="cuda")
    ids = torch.as_tensor(prompt, device="cuda")
    batch, prefix = ids.shape
    cache = net.allocate(batch, prefix+limit)
    skip = net.s.middle(skipped)
    ended = torch.zeros(batch, device="cuda", dtype=torch.bool)
    tokens = []
    for step in range(limit):
        pos = 0 if step == 0 else prefix+step-1
        new = net(ids, skip, cache, pos, True, last_reader_only=True)[:, 0].argmax(-1)
        field, offset = divmod(step, 4)
        if field < cap.REPORT_FIELDS and offset in (1, 2):
            slot_matches = tokens[4*field] == expected_attr[:, field]
            substitute = (~ended) & slot_matches & (forced[:, step] != cap.BLANK)
            new = torch.where(substitute, forced[:, step], new)
        tokens.append(new)
        ids = new[:, None]
        ended |= new == cap.EOS
        if bool(ended.all()):
            break
    output = torch.stack(tokens, dim=1).cpu().numpy()
    return output, np.zeros_like(output, dtype=bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed26", type=Path, required=True)
    parser.add_argument("--fixed36", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dyn.configure(40000, "multicopy", 147)
    db = cap.fact_table(40000, 147)
    scores = {}
    for label, arm in (("fixed26", "static26"), ("fixed36", "full36")):
        run = getattr(args, label)
        net = load_report(run, arm, 147)
        standard = dyn.report_scores(net, db, "test", dyn.skip_of(label), entities=dyn.HELD_OUT)
        with patch.object(dyn, "generate", forced_copy_from_prompt):
            override = dyn.report_scores(net, db, "test", dyn.skip_of(label), entities=dyn.HELD_OUT)
        keys = ("exact", "all_recalled", "recalled", "copied", "eos")
        print(label, "standard", [standard[k] for k in keys], "copy override", [override[k] for k in keys], flush=True)
        scores[label] = dict(run=str(run), regular=standard, prompted_copy_override=override)
    write_json(args.out, dict(seed=147, device=torch.cuda.get_device_name(), scores=scores,
                             protocol="Override copy-value positions using the prompt if the model generated the matching field identifier. Other tokens follow autoregressive decoding."))


if __name__ == "__main__":
    main()
