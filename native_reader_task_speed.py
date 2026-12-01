"""Time prescribed singleton routes and the full prefill cost of short numeric answers."""
import argparse
import random
import statistics
import time

import torch

from native_reader_dense_data import RUN, dump
from native_reader_model import ReaderLM, Shape


@torch.inference_mode()
def benchmark(width, mode):
    threshold = mode == "threshold"
    torch.manual_seed(9372 if threshold else 1932)
    rng = random.Random(99332 if threshold else 3833)
    shape = Shape(width, width//128, width//512, 32768)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        net = ReaderLM(shape, True).eval()
        torch.set_default_dtype(torch.float32)
    lengths = (2048,) if threshold else (20, 44, 56, 238, 850)
    slots = 40 if threshold else 4
    doc = {"width": width, "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
           "batch": 1, "slots": slots, "simulated_weights": True, "routing": "supplied offline, no selector"}
    measured = {}
    for length in lengths:
        ids = torch.randint(0, 32768, (1, length+(41 if threshold else 8)), device="cuda")
        cache = net.allocate(1, length+(40 if threshold else 8))
        if threshold:
            net(ids[:, :length], cache=cache, last=True)
        cases = [(0, 0), (11, 24), (11, 28), (11, 32), (15, 18), (15, 28), (15, 32)] if threshold else [(0, 0), (11, 4), (15, 4)]
        samples = {}
        for rep in range(7):
            order = cases.copy()
            rng.shuffle(order)
            for k, n in order:
                schedule = [shape.middle(k)]*n + [()]*(slots-n)
                if threshold:
                    rng.shuffle(schedule)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if not threshold:
                    net(ids[:, :length], cache=cache, last=True).argmax(-1)
                    torch.cuda.synchronize()
                mid = time.perf_counter() if not threshold else start
                for t, skip in enumerate(schedule):
                    net(ids[:, length+t:length+t+1], skip, cache, length+t, last=True).argmax(-1)
                torch.cuda.synchronize()
                end = time.perf_counter()
                if rep:
                    key = f"{k}/{n}" if threshold else f"decode_ms_{k}"
                    samples.setdefault(key, []).append(1000*(end-mid)/slots)
                    if not threshold:
                        samples.setdefault("prefill_ms", []).append(1000*(mid-start))
        medians = {key: statistics.median(vals) for key, vals in samples.items()}
        if threshold:
            doc.update(context=length, ms_per_token=samples, medians=medians,
                       speedup={key: medians["0/0"]/val for key, val in medians.items()})
        else:
            measured[str(length)] = medians
    if not threshold:
        doc["ms"] = measured
    dump(RUN/f"{mode}-width-{width}.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", choices=(4096, 5120), type=int)
    parser.add_argument("mode", choices=("numeric", "threshold"))
    args = parser.parse_args()
    benchmark(args.width, args.mode)
