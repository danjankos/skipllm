"""Paired source-depth interventions on W8's last two full-attention readers."""

from unittest.mock import patch

import numpy as np
import torch

import writer_bridge as bridge
from writer_followup import route, save
from writer_kv23 import RUN, W8
from writer_placement import data, load, metrics


def rel(change, base):
    return change.float().norm() / base.float().norm()


def rescale(base, direction, fraction):
    return (base.float() + direction.float() * (fraction / rel(direction, base))).to(
        base.dtype
    )


@torch.inference_mode()
def run():
    model, _ = load()
    net = model.model.language_model
    layer_ids = {id(layer): i for i, layer in enumerate(net.layers)}
    reader = bridge.read
    cases = (
        "K",
        "V",
        "KV",
        "V_at_10pct",
        "V_direction_at_exit_1pct",
        "noise_at_exit_1pct",
    )
    rows = []
    for ix, row in enumerate(data()["test"][32:]):
        ids = torch.tensor([row["ids"]], device=model.device)
        inputs, outputs = {}, {}

        def snapshot(layer, h, bank, emb, mask, inputs=inputs, outputs=outputs):
            i = layer_ids[id(layer)]
            inputs[i] = (h, bank, emb, mask)
            outputs[i] = reader(layer, h, bank, emb, mask)
            return outputs[i]

        with patch.object(bridge, "read", snapshot), route(model, W8, 24):
            deployed = model(input_ids=ids[:, :-1], use_cache=False).logits

        def replay(i, hidden, inputs=inputs):
            for j in range(i + 1, 24):
                _, bank, emb, mask = inputs[j]
                hidden = reader(net.layers[j], hidden, bank, emb, mask)
            return hidden, model.lm_head(net.norm(hidden))

        one = {"id": row["id"], "layers": {}}
        gen = torch.Generator(device=model.device).manual_seed(271120 + ix)
        noise = torch.randn(outputs[19].shape, generator=gen, device=model.device)
        for i in (19, 23):
            layer = net.layers[i]
            h, bank, emb, mask = inputs[i]
            own = bridge.write(layer, h, emb, None)
            lag = bridge.write(layer, inputs[i - 3][0], emb, None)
            factual = own if i == 19 else lag
            assert all(torch.equal(a, b) for a, b in zip(factual, bank, strict=True))
            _, check = replay(i, outputs[i])
            assert torch.equal(deployed, check)
            del check
            mixes = {}

            def capture(module, args, out, mixes=mixes):
                mixes["current"] = out

            with layer.self_attn.o_proj.register_forward_hook(capture):
                ref_exit = reader(layer, h, own, emb, mask)
                ref_mix = mixes["current"]
                ref_end, ref_pred = replay(i, ref_exit)
                d_k, d_v = [
                    a.float() - b.float() for a, b in zip(lag, own, strict=True)
                ]
                rec = {
                    "K_relative": rel(d_k, own[0]).item(),
                    "V_relative": rel(d_v, own[1]).item(),
                }
                for name in cases:
                    if name in ("K", "V", "KV", "V_at_10pct"):
                        k = lag[0] if name in ("K", "KV") else own[0]
                        v = lag[1] if name in ("V", "KV") else own[1]
                        if name == "V_at_10pct":
                            v = rescale(own[1], d_v, 0.10)
                        altered = reader(layer, h, (k, v), emb, mask)
                        mix_change = rel(
                            mixes["current"].float() - ref_mix.float(), h
                        ).item()
                        v_size = rel(v.float() - own[1].float(), own[1]).item()
                        if name == "V":
                            v_direction = altered.float() - ref_exit.float()
                    else:
                        direction = v_direction if name.startswith("V_") else noise
                        altered = rescale(ref_exit, direction, 0.01)
                        mix_change, v_size = None, None
                    final, pred = replay(i, altered)
                    stats = metrics(pred, ref_pred, ids[:, 1:])
                    rec[name] = {
                        "flips": 1 - stats["match"] / stats["n"],
                        "kl": stats["kl"] / stats["n"],
                        "n": stats["n"],
                        "exit": rel(
                            altered.float() - ref_exit.float(), ref_exit
                        ).item(),
                        "final": rel(final.float() - ref_end.float(), ref_end).item(),
                        "mixer_over_input": mix_change,
                        "v_size": v_size,
                    }
                one["layers"][i] = rec
        rows.append(one)
        if ix % 16 == 0:
            print(ix, flush=True)
    draws = np.random.default_rng(271127).integers(len(rows), size=(10000, len(rows)))
    summary = {}
    for case in cases:
        group = {}
        for field in ("flips", "kl", "exit", "final", "mixer_over_input", "v_size"):
            if rows[0]["layers"][19][case][field] is None:
                continue
            a, b = (
                np.array([r["layers"][i][case][field] for r in rows]) for i in (19, 23)
            )
            group[field] = {
                "19": a.mean(),
                "23": b.mean(),
                "delta23_minus19": (b - a).mean(),
                "ci95": np.quantile(
                    (b - a)[draws].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
        summary[case] = group
    raw = {
        str(i): {
            f: np.mean([r["layers"][i][f] for r in rows])
            for f in ("K_relative", "V_relative")
        }
        for i in (19, 23)
    }
    save(
        RUN / "why23.json",
        {
            "hardware": torch.cuda.get_device_name(),
            "texts": len(rows),
            "raw": raw,
            "summary": summary,
            "rows": rows,
            "control": "Within-bank own reader input vs three layers earlier. Clamp all other memory read tensors. Replayed factual logits checked bitwise for both layers on every passage.",
        },
    )


if __name__ == "__main__":
    run()
