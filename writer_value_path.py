"""Trace where the input to W8's last value projection changes on fixed tokens."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

import writer_bridge as bridge
from writer_followup import route, save
from writer_kv23 import RUN, W8
from writer_placement import data, load, metrics


def trace_passage(model, net, row):
    ids = torch.tensor([row["ids"]], device=model.device)
    entries, residuals, saved = {}, {}, {}
    reader = bridge.read

    def observe(layer, h, bank, emb, mask):
        i = layer_ids[id(layer)]
        entries[i] = h
        if i == 23:
            saved.update(bank=bank, emb=emb, mask=mask)
        return reader(layer, h, bank, emb, mask)

    layer_ids = {id(layer): i for i, layer in enumerate(net.layers)}

    def record_input(i):
        def hook(module, args):
            residuals[i] = args[0]

        return hook

    with (
        ExitStack() as hooks,
        patch.object(bridge, "read", observe),
        route(model, W8, 24),
    ):
        for i in (20, 21, 22):
            hooks.enter_context(
                net.layers[i].post_attention_layernorm.register_forward_pre_hook(
                    record_input(i)
                )
            )
        baseline = model(input_ids=ids[:, :-1], use_cache=False).logits
    layer = net.layers[23]

    def predict(source):
        _, v = bridge.write(layer, source, saved["emb"], None)
        out = reader(
            layer, entries[23], (saved["bank"][0], v), saved["emb"], saved["mask"]
        )
        return model.lm_head(net.norm(out))

    pre = entries[20].float()
    mixer = sum(residuals[i].float() - entries[i].float() for i in (20, 21, 22))
    mlp = sum(entries[i + 1].float() - residuals[i].float() for i in (20, 21, 22))
    together = (pre + mixer + mlp).to(entries[20].dtype)
    assert torch.equal(together, entries[23])
    ref = predict(entries[23])
    choices = {f"entry{i}": entries[i] for i in range(20, 24)}
    choices.update(
        gdn_updates_only=(pre + mixer).to(entries[20].dtype),
        mlp_updates_only=(pre + mlp).to(entries[20].dtype),
    )
    for i in (20, 21, 22):
        ffn_delta = entries[i + 1].float() - residuals[i].float()
        gdn_delta = residuals[i].float() - entries[i].float()
        choices[f"only_ffn{i}"] = (pre + ffn_delta).to(entries[20].dtype)
        choices[f"omit_ffn{i}"] = (entries[23].float() - ffn_delta).to(
            entries[20].dtype
        )
        choices[f"omit_gdn{i}"] = (entries[23].float() - gdn_delta).to(
            entries[20].dtype
        )
    obs = {}
    for k, v in choices.items():
        pred = predict(v)
        if k == "entry20":
            assert torch.equal(baseline, pred)
        stat = metrics(pred, ref, ids[:, 1:])
        obs[k] = {
            "flips": 1 - stat["match"] / stat["n"],
            "kl": stat["kl"] / stat["n"],
        }
    return {"id": row["id"], "cases": obs}


@torch.inference_mode()
def run():
    model, _ = load()
    net = model.model.language_model
    rows = [trace_passage(model, net, row) for row in data()["test"][32:]]
    draws = np.random.default_rng(271128).integers(len(rows), size=(10000, len(rows)))
    summary = {}
    for k in rows[0]["cases"]:
        summary[k] = {}
        for field in ("flips", "kl"):
            x = np.array([r["cases"][k][field] for r in rows])
            summary[k][field] = {
                "mean": x.mean(),
                "ci95": np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(),
            }
    save(
        RUN / "value-path.json",
        {
            "rows": rows,
            "summary": summary,
            "protocol": "All W8 banks and K23 source20 held fixed. Reference V23 uses the student's actual layer23 input. Residual updates taken from unmodified W8 then summed into the source only, before input normalization. No online writer or latency claim.",
        },
    )


if __name__ == "__main__":
    run()
