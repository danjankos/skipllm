"""Randomized within-passage wall timing and GPU-kernel profiles of deployable writer layouts."""

import argparse
import random
from statistics import median
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

from writer_followup import LAYOUTS, RUN, route, save
from writer_placement import data, load, step_cost
from writer_trial import conditional


@torch.inference_mode()
def main(tail=False):
    model, _ = load()
    arms = {a: (s, 24) for a, s in LAYOUTS.items()}
    arms.update({f"{a}@{s[-1]}": (s, s[-1]) for a, s in LAYOUTS.items() if s})
    arms.update({f"W2@{d}": (LAYOUTS["W2"], d) for d in (21, 22, 23)})
    if tail:
        arms = {
            "W0": ((), 24),
            "W2": (LAYOUTS["W2"], 24),
            **{
                f"{path}-{d}": (LAYOUTS["W2"], d)
                for d in (21, 22, 23)
                for path in ("own", "tail")
            },
        }
    counters, records, kernels = {}, [], {}
    rng = random.Random(271178)
    for trial, r in enumerate(data()["test"][32:38]):
        ids = torch.tensor([r["ids"]], device=model.device)
        trial_wall = {}
        for a in rng.sample(list(arms), len(arms)):
            s, d = arms[a]
            with route(model, s, d, keep_tail=a.startswith("tail-")):
                if trial == 0:
                    counters[a] = step_cost(model, ids)
                cache = conditional(model, ids[:, :40]).past_key_values
                torch.cuda.synchronize()
                start = perf_counter()
                for j in range(40, 56):
                    out = conditional(model, ids[:, j : j + 1], cache)
                    out.logits.argmax(-1).item()
                    cache = out.past_key_values
                torch.cuda.synchronize()
                trial_wall[a] = (perf_counter() - start) * 1000 / 16
                if trial in (1, 3, 5):
                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                    ) as prof:
                        out = conditional(model, ids[:, 56:57], cache)
                        torch.cuda.synchronize()
                    device = [
                        e
                        for e in prof.events()
                        if e.device_type == torch.autograd.DeviceType.CUDA
                        and not e.name.startswith(("[memory]", "Memcpy", "Memset"))
                    ]
                    if not device:
                        raise RuntimeError(
                            "Device profiler did not return kernel events"
                        )
                    kernels.setdefault(a, []).append(
                        {
                            "article": r["id"],
                            "kernels": len(device),
                            "sum_kernel_ms": sum(
                                e.time_range.elapsed_us() for e in device
                            )
                            / 1000,
                        }
                    )
        if trial:
            records.append({"article": r["id"], "ms_per_token": trial_wall})
    full = [counters[a] for a in LAYOUTS if a in counters]
    for field in (
        "cache_bytes_41",
        "suffix_writer_projection_calls",
        "matrix_flops",
        "matrix_operand_bytes",
    ):
        assert len({r[field] for r in full}) == 1, field
    save(
        RUN / ("path-latency.json" if tail else "latency.json"),
        {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "protocol": "B1 BF16 SDPA, same 40-token prompt length, forced 16 cached decode steps, warmup + 5 randomized paired wall trials. Three independent single-step Kineto traces at cache length 56; kernel durations summed; memcpy and memset excluded. No oracle.",
            "counter_scope": "Linear/mm/addmm/bmm incl. LM head; logical operands, not measured HBM traffic.",
            "counters": counters,
            "wall_trials": records,
            "kernel_trials": kernels,
            "wall_ms": {a: median(r["ms_per_token"][a] for r in records) for a in arms},
            "kernel_ms": {
                a: median(r["sum_kernel_ms"] for r in kernels[a]) for a in arms
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tail", action="store_true")
    main(parser.parse_args().tail)
