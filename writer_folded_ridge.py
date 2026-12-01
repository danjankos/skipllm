"""Fit normalized writer inputs on matched reference or W8-generated histories, then fold into native projections."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from writer_alignment import WriterWeights
from writer_followup import generate, read, route, save
from writer_kv23 import RUN, W8
from writer_placement import data, load
from writer_ridge_data import DESIGN, ROLLOUT

BANKS = (21, 22, 23)
GROUPS = {"all": BANKS, "gdn": (21, 22), "kv": (23,)}
SPLIT = "folded-ridge"
ARMS = ("W8", "W0", *(f"{c}-{g}" for c in ("human", "rollout") for g in GROUPS))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_rows(calibration, spec):
    train = data()["train"]
    assert (
        hashlib.sha256(json.dumps(train, sort_keys=True).encode()).hexdigest()
        == spec["train_sha256"]
    )
    prompts = {q["id"]: q for q in spec["rollouts"]}
    for row in train:
        ids = row["ids"][:-1]
        target = len(ids)
        prefix = 0
        tail_weight = 1.0
        capped = False
        if calibration == "rollout" and row["source"] == "gsm8k-train":
            q = prompts[row["id"]]
            r = read(ROLLOUT / f"{q['id']}.json")
            tokens = r["span_token_ids"]
            assert (r["id"], r["site"]) == (q["id"], q["site"])
            assert len(tokens) == r["steps"] - int(r["eos"]) and len(tokens) > 1
            assert (
                hashlib.sha256(str(tokens).encode()).hexdigest()
                == r["generated_ids_sha256"]
            )
            assert ids[: len(q["ids"])] == q["ids"]
            prefix = len(q["ids"])
            ids = q["ids"] + tokens[:-1]
            tail_weight = (target - prefix) / (len(ids) - prefix)
            capped = not r["eos"]
        assert abs(prefix + (len(ids) - prefix) * tail_weight - target) < 1e-6
        yield row["source"], ids, prefix, tail_weight, target, capped


def capture(model, ids, sources):
    layers = model.model.language_model.layers
    rows, entries = {}, {}

    def retain(store, key):
        def hook(_, args):
            assert key not in store
            store[key] = args[0].detach()

        return hook

    with ExitStack() as hooks, route(model, sources, 24):
        for j in BANKS:
            m = (
                layers[j].self_attn.k_proj
                if j == 23
                else layers[j].linear_attn.in_proj_qkv
            )
            hooks.enter_context(m.register_forward_pre_hook(retain(rows, j)))
        for j in (20,) if sources else BANKS:
            hooks.enter_context(layers[j].register_forward_pre_hook(retain(entries, j)))
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    for j in BANKS:
        assert torch.equal(
            rows[j], layers[j].input_layernorm(entries[20 if sources else j])
        )
    return {j: x.squeeze(0).float() for j, x in rows.items()}


@torch.inference_mode()
def fit(calibration):
    start = perf_counter()
    spec = read(DESIGN)
    model, _ = load()
    device = model.device
    layers = model.model.language_model.layers
    w = WriterWeights(layers, BANKS)
    d = layers[23].self_attn.k_proj.in_features
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(d, dtype=torch.float64, device=device)
    gram, cross = (
        {j: torch.zeros(d, d, device=device) for j in BANKS} for _ in range(2)
    )
    counts = defaultdict(
        lambda: {"sequences": 0, "positions": 0, "weighted": 0, "capped": 0}
    )
    for index, (source, seq, prefix, scale, effective, capped) in enumerate(
        training_rows(calibration, spec), 1
    ):
        ids = torch.tensor([seq], device=device)
        x = capture(model, ids, W8)
        y = capture(model, ids, ())
        for j in BANKS:
            weighted = x[j].clone()
            weighted[prefix:].mul_(scale)
            gram[j].addmm_(weighted.T, x[j])
            cross[j].addmm_(weighted.T, y[j] - x[j])
        c = counts[source]
        c["sequences"] += 1
        c["positions"] += len(seq)
        c["weighted"] += effective
        c["capped"] += int(capped)
        if index % 100 == 0:
            print(calibration, index, flush=True)
    assert sum(c["weighted"] for c in counts.values()) == 108100
    maps, merged, report = {}, {}, {}
    for j in BANKS:
        g = gram.pop(j).double()
        c = cross.pop(j).double()
        penalty = (g.trace() / d).item() * spec["ridge_factor"]
        g = (g + g.T) * 0.5 + penalty * eye
        a = torch.linalg.solve(g, c)
        err = ((g @ a - c).norm() / c.norm()).item()
        assert err < 1e-6 and a.isfinite().all()
        m = eye + a
        maps[j] = m.float()
        fold_error = 0.0
        for k, (module, first) in w.projections.items():
            if int(k.split("_", 1)[0]) != j:
                continue
            orig = module.weight[first:].detach().double()
            folded = orig @ m.T
            # Check a sample from actual W8 against the explicit two-projection path.
            probe = x[j][:4].double()
            expected = (probe @ m) @ orig.T
            discrepancy = (
                (probe @ folded.T - expected).norm() / expected.norm()
            ).item()
            assert discrepancy < 1e-8
            fold_error = max(fold_error, discrepancy)
            merged[k] = folded.to(module.weight.dtype).cpu().contiguous()
        report[j] = {
            "lambda": penalty,
            "solve_relative_residual": err,
            "fp64_fold_relative_error": fold_error,
        }
    # Compare held-out normalized inputs and actual pre-norm/pre-conv projection rows.
    acc = defaultdict(lambda: [0.0] * 3)
    for row in data()["calibration"]:
        ids = torch.tensor([row["ids"][:-1]], device=device)
        x, y = capture(model, ids, W8), capture(model, ids, ())

        def errors(key, base, fitted, ref):
            out = acc[key]
            for n, t in enumerate((base - ref, fitted - ref, ref)):
                out[n] += t.float().square().sum().item()

        for j in BANKS:
            errors(str(j), x[j], x[j] @ maps[j], y[j])
        for k, (module, first) in w.projections.items():
            j = int(k.split("_", 1)[0])
            weight = module.weight[first:].float()
            errors(
                k,
                x[j] @ weight.T,
                x[j] @ merged[k].to(device, torch.float32).T,
                y[j] @ weight.T,
            )
    folder = RUN / SPLIT
    folder.mkdir(exist_ok=True)
    path = folder / (calibration + ".safetensors")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    save_file(merged, str(tmp))
    tmp.replace(path)
    save(
        folder / (calibration + "-fit.json"),
        {
            "calibration": calibration,
            "gpu": torch.cuda.get_device_name(),
            "training": counts,
            "offline_seconds": perf_counter() - start,
            "solve": report,
            "train_sha256": spec["train_sha256"],
            "dev_sha256": spec["dev_sha256"],
            "checkpoint_sha256": digest(path),
            "fit_coefficients": d * d * len(BANKS),
            "folded_weight_elements": sum(t.numel() for t in merged.values()),
            "keys": list(merged),
            "validation_sequences": len(data()["calibration"]),
            "relative_squared_error": {
                k: {"base": a / c, "folded": b / c} for k, (a, b, c) in acc.items()
            },
        },
    )


def worker(site, calibration):
    model, tok = load()
    folder = RUN / SPLIT
    path = folder / (calibration + ".safetensors")
    sha = digest(path)
    assert sha == read(folder / (calibration + "-fit.json"))["checkpoint_sha256"]
    learned = load_file(str(path))
    w = WriterWeights(model.model.language_model.layers, BANKS)
    assert set(learned) == set(w.projections)
    rows = read(RUN / "online-pulse-design.json")["panel"]
    for group, banks in GROUPS.items():
        arm = calibration + "-" + group
        # Restore the original rows for every unselected bank on each arm change.
        with torch.no_grad():
            for k, (m, first) in w.projections.items():
                j = int(k.split("_", 1)[0])
                weight = learned[k] if j in banks else w.weights[k]
                m.weight[first:].copy_(weight)
                assert torch.equal(
                    m.weight[first:].cpu(),
                    weight.to(dtype=m.weight.dtype, device="cpu"),
                )
        for row in rows:
            if row["site"] != site:
                continue
            out = folder / arm / f"{row['id']}.json"
            if out.exists():
                continue
            out.parent.mkdir(exist_ok=True)
            with out.with_suffix(".claim").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not out.exists():
                    result = generate(model, tok, row, "W8", max_new_tokens=2048)
                    save(
                        out,
                        {**result, "arm": arm, "site": site, "checkpoint_sha256": sha},
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("fit", "local", "diamond", "x570"))
    p.add_argument("calibration", choices=("human", "rollout"))
    a = p.parse_args()
    if a.action == "fit":
        fit(a.calibration)
    else:
        worker(a.action, a.calibration)
