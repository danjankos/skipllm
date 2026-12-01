"""Check folded W8's persistent states, execution cost, and restoration against its own full path."""

import argparse
import fcntl

import torch
from safetensors.torch import load_file

from writer_alignment import WriterWeights
from writer_bridge import cache_fields, compare_cache
from writer_folded_ridge import BANKS, SPLIT, digest
from writer_followup import read, route, save
from writer_kv23 import RUN, W8
from writer_latency import MatrixCounts
from writer_placement import load
from writer_trial import conditional


@torch.inference_mode()
def check_restoration(model, pieces, depths):
    full = mixed = None
    fields = []
    for tokens, depth in zip(pieces, depths, strict=True):
        with route(model, W8, 24):
            ref = conditional(model, tokens, full)
        with route(model, W8, depth):
            out = conditional(model, tokens, mixed)
        full, mixed = ref.past_key_values, out.past_key_values
        assert compare_cache(full, mixed)
        assert torch.equal(ref.logits, out.logits) == (depth == 24)
        fields.append(len(dict(cache_fields(full))))
    return fields


@torch.inference_mode()
def audit(site, calibration):
    folder = RUN / SPLIT
    filename = folder / f"{calibration}-audit-{site}.json"
    if filename.exists():
        return
    with filename.with_suffix(".claim").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        model, _ = load()
        layers = model.model.language_model.layers
        w = WriterWeights(layers, BANKS)
        ids = torch.tensor(
            [read(RUN / "online-pulse-design.json")["panel"][0]["ids"][:44]],
            device=model.device,
        )
        pieces = (
            ids[:, :40],
            ids[:, 40:41],
            ids[:, 41:42],
            ids[:, 42:43],
            ids[:, 43:44],
        )
        assert all(t.shape[-1] > 0 for t in pieces)

        def measure():
            with route(model, W8, 24):
                ca = conditional(model, pieces[0]).past_key_values
                counter = MatrixCounts()
                with counter:
                    out = conditional(model, pieces[1], ca)
            size = sum(
                v.numel() * v.element_size()
                for _, v in cache_fields(out.past_key_values)
            )
            assert counter.flops > 0 and size > 0
            return (counter.flops, counter.operand_bytes, size), out.logits

        base, base_logits = measure()
        projpath = folder / (calibration + ".safetensors")
        sha = digest(projpath)
        assert sha == read(folder / (calibration + "-fit.json"))["checkpoint_sha256"]
        learned = load_file(str(projpath))
        untouched = {
            j: layers[j]
            .linear_attn.in_proj_qkv.weight[: layers[j].linear_attn.key_dim]
            .clone()
            for j in (21, 22)
        }
        for k, (m, first) in w.projections.items():
            m.weight[first:].copy_(learned[k])
        for j, t in untouched.items():
            assert torch.equal(
                layers[j].linear_attn.in_proj_qkv.weight[: t.shape[0]], t
            )
        metrics, folded_logits = measure()
        assert metrics == base and not torch.equal(base_logits, folded_logits)
        depths = [20, 24, 21, 22, 24]
        fields = check_restoration(model, pieces, depths)
        save(
            filename,
            {
                "gpu": torch.cuda.get_device_name(),
                "checkpoint_sha256": sha,
                "depths": depths,
                "piece_lengths": [p.shape[-1] for p in pieces],
                "cache_fields_checked": fields,
                "cache_exact_after_each_step": True,
                "own_full_logits_exact_after_restore": True,
                "gdn_query_projection_rows_unchanged": True,
                "full_depth_cost_equal_to_w8": True,
                "executed_decode_matrix_flops": metrics[0],
                "logical_matrix_operand_bytes": metrics[1],
                "cache_bytes_at41": metrics[2],
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("site")
    p.add_argument("calibration")
    a = p.parse_args()
    audit(a.site, a.calibration)
