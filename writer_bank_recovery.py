"""Restore each displaced memory family to its own student layer during full decoding."""

import random
import sys
from contextlib import ExitStack

import torch

from writer_bridge import relocated
from writer_followup import greedy_decode, read, save
from writer_kv23 import RUN
from writer_trial import conditional

ARMS = {"own-gdn": (21, 22), "own-kv": (23,)}


def mapping(arm):
    own = ARMS[arm]
    return {i: i if i in own else min(i, 20) for i in range(16, 24)}


def prepare():
    panel = read(RUN / "retention-design.json")["retention-dev"]
    scored = read(RUN / "retention-long-scores.json")["rows"]
    rng = random.Random(27112758)
    selected = []
    for w0, w8, n in [
        (True, False, 32),
        (False, True, 32),
        (True, True, 16),
        (False, False, 16),
    ]:
        candidates = [
            r
            for r in panel
            if (
                scored["W0"][str(r["id"])]["correct"],
                scored["W8"][str(r["id"])]["correct"],
            )
            == (w0, w8)
        ]
        selected.extend(
            {**r, "w0_correct": w0, "w8_correct": w8} for r in rng.sample(candidates, n)
        )
    rng.shuffle(selected)
    design = {
        "bank-recovery": selected,
        "sources": {
            a: {str(i): entry for i, entry in mapping(a).items()} for a in ARMS
        },
        "seed": 27112758,
        "purpose": "Outcome-stratified localization on 96 previously scored 2048-token questions, 32 native-only, 32 W8-only, 16 both-correct, 16 both-wrong. Outcomes are final generated answers within each stratum. Do not interpret the enriched total as population accuracy.",
        "protocol": "Full 24-layer W8, same weights, original question hardware, 2048-token greedy cap. Restore only the selected banks to their own student entries throughout prompt and decode. Native and W8 final answers already available; no external teacher in the forward pass. Deepest required entry moves to 22 or 23; diagnostic only.",
    }
    path = RUN / "bank-recovery-design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Frozen restoration design differs")
    save(path, design)


@torch.inference_mode()
def generate_mapped(model, tok, row, banks):
    with relocated(model.model.language_model.layers, 16, [24], source_by_bank=banks):
        out = greedy_decode(
            model,
            tok,
            row,
            lambda ids, cache: conditional(model, ids, cache),
            max_new_tokens=2048,
        )
    return {**out, "bank_sources": banks, "sources": sorted(set(banks.values()))}


def generate(model, tok, row, arm):
    return generate_mapped(model, tok, row, mapping(arm))


@torch.inference_mode()
def audit():
    from writer_placement import load

    model, _ = load()
    layers = model.model.language_model.layers
    tokens = read(RUN / "bank-recovery-design.json")["bank-recovery"][0]["ids"]
    ids = torch.tensor([tokens], device=model.device)
    verified = {}
    for arm in ARMS:
        banks = mapping(arm)
        cache = None
        checks = []
        with relocated(layers, 16, [24], source_by_bank=banks):
            for seq in (ids[:, :32], ids[:, 32:33]):
                inputs, entries = {}, {}

                def capture(store, name):
                    def hook(_module, args):
                        store.setdefault(name, []).append(args[0].detach())

                    return hook

                with ExitStack() as hooks:
                    for source in set(banks.values()):
                        hooks.enter_context(
                            layers[source].register_forward_pre_hook(
                                capture(entries, source)
                            )
                        )
                    for i in (21, 22, 23):
                        layer = layers[i]
                        modules = (
                            (("qkv", layer.linear_attn.in_proj_qkv),)
                            if i != 23
                            else (
                                ("k", layer.self_attn.k_proj),
                                ("v", layer.self_attn.v_proj),
                            )
                        )
                        for name, module in modules:
                            hooks.enter_context(
                                module.register_forward_pre_hook(
                                    capture(inputs, (i, name))
                                )
                            )
                    cache = conditional(model, seq, cache).past_key_values
                for (i, _), values in inputs.items():
                    entry = entries[banks[i]]
                    assert len(values) == len(entry) == 1 and torch.equal(
                        values[0], layers[i].input_layernorm(entry[0])
                    )
                assert len(inputs) == 4
                checks.append(
                    {"tokens": seq.shape[1], "all_four_projector_inputs_exact": True}
                )
        verified[arm] = checks
    save(
        RUN / "bank-recovery-source-check.json",
        {"gpu": torch.cuda.get_device_name(), "checks": verified},
    )


if __name__ == "__main__":
    audit() if sys.argv[1:] == ["audit"] else prepare()
