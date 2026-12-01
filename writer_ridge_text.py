"""Measure original-teacher agreement on the same 96 WikiText passages for all six folded Writers."""

import torch
from safetensors.torch import load_file

from writer_alignment import WriterWeights
from writer_folded_ridge import BANKS, GROUPS, SPLIT, digest
from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_placement import aggregate, data, load, metrics
from writer_result import paired


@torch.inference_mode()
def main():
    model, _ = load()
    weights = WriterWeights(model.model.language_model.layers, BANKS)
    base = {
        k: m.weight[first:].clone() for k, (m, first) in weights.projections.items()
    }
    arms = {"W8": base}
    hashes = {}
    for cal in ("human", "rollout"):
        path = RUN / SPLIT / (cal + ".safetensors")
        hashes[cal] = digest(path)
        assert (
            hashes[cal] == read(RUN / SPLIT / (cal + "-fit.json"))["checkpoint_sha256"]
        )
        learned = load_file(str(path), device=str(model.device))
        for group, banks in GROUPS.items():
            arms[cal + "-" + group] = {
                k: learned[k] if int(k.split("_", 1)[0]) in banks else v
                for k, v in base.items()
            }

    def install(rows):
        for k, (m, first) in weights.projections.items():
            m.weight[first:].copy_(rows[k])

    out = {a: [] for a in arms}
    for row in data()["test"][32:]:
        ids = torch.tensor([row["ids"]], device=model.device)
        install(base)
        teacher = model(input_ids=ids[:, :-1], use_cache=False).logits
        with route(model, W8, 24):
            for arm, params in arms.items():
                install(params)
                z = model(input_ids=ids[:, :-1], use_cache=False).logits
                out[arm].append({"id": row["id"], **metrics(z, teacher, ids[:, 1:])})
    old = read(RUN / "text-kv.json")["rows"]["W8"]
    assert len(out["W8"]) == 96 and all(
        (a["id"], a["n"], a["match"]) == (b["id"], b["n"], b["match"])
        for a, b in zip(old, out["W8"], strict=True)
    )
    save(
        RUN / SPLIT / "text.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "checkpoint_sha256": hashes,
            "archived_w8_match_counts_exact": True,
            "summary": {a: aggregate(v) for a, v in out.items()},
            "paired_against_W8": {
                arm: paired(values, out["W8"])
                for arm, values in out.items()
                if arm != "W8"
            },
            "rows": out,
        },
    )


if __name__ == "__main__":
    main()
