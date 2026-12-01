"""Move one native suffix bank at a time while holding all other W8 sources fixed."""

import argparse

import torch

from writer_bridge import relocated
from writer_followup import LAYOUTS, RUN, route, save
from writer_placement import aggregate, data, forced, load, step_cost
from writer_result import paired


@torch.inference_mode()
def main():
    model, _ = load()
    layers = model.model.language_model.layers
    base = {bank: min(bank, 20) for bank in range(16, 24)}
    maps = {
        f"bank{bank}@{source}": {**base, bank: source}
        for bank in range(17, 24)
        for source in range(16, base[bank])
    }

    def make(mapping):
        assert max(mapping.values()) == 20
        return relocated(layers, 16, [24], source_by_bank=mapping)

    layouts = {"W8": lambda: route(model, LAYOUTS["W8"], 24)}
    layouts.update(
        {
            name: lambda placement=placement: make(placement)
            for name, placement in maps.items()
        }
    )
    ds = data()
    ids = torch.tensor([ds["calibration"][0]["ids"]], device=model.device)
    with make(base):
        z = model(input_ids=ids, use_cache=False).logits
    with layouts["W8"]():
        assert torch.equal(z, model(input_ids=ids, use_cache=False).logits)
    costs = {}
    for a, ctx in layouts.items():
        with ctx():
            costs[a] = step_cost(model, ids)
    assert len({tuple(sorted(c.items())) for c in costs.values()}) == 1
    out = {
        "base": base,
        "maps": maps,
        "costs": costs,
        "gpu": torch.cuda.get_device_name(),
        "design": "Untrained single-bank intervention on W8. Identical maximum source 20; all other banks and full depth held fixed. Descriptive; no placement selected by this scan.",
    }
    for k, rows in (("val", ds["calibration"]), ("test", ds["test"][32:])):
        values = forced(model, rows, layouts)
        out[k] = {
            "rows": values,
            "summary": {a: aggregate(v) for a, v in values.items()},
            "paired_vs_W8": {
                a: paired(v, values["W8"]) for a, v in values.items() if a != "W8"
            },
        }
    save(RUN / "bank-probe.json", out)


@torch.inference_mode()
def tail_text():
    model, _ = load()
    ds = data()
    tail_layouts = {
        f"tail-{d}": lambda depth=d: route(model, LAYOUTS["W2"], depth, keep_tail=True)
        for d in (21, 22, 23)
    }
    tail_rows = forced(model, ds["test"][32:], tail_layouts)
    save(
        RUN / "tail-text.json",
        {"rows": tail_rows, "summary": {a: aggregate(v) for a, v in tail_rows.items()}},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tail", action="store_true")
    tail_text() if p.parse_args().tail else main()
