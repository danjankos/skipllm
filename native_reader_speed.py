"""Measure no-router, batch-one decode paths and break-even selection rates."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from native_reader_model import ReaderLM, Shape

ROOT = Path(__file__).resolve().parent / "results/native-reader/speed"
SKIPS = [0, 4, 7, 9, 11, 13, 15]


@torch.inference_mode()
def run(width, mixed=False):
    torch.manual_seed(168)
    mini = width == 768
    s = Shape(width, width//(64 if mini else 128), width//(256 if mini else 512),
              4096 if mini else 32768)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        model = ReaderLM(s, shared=True).eval()
        torch.set_default_dtype(torch.float32)
    doc = {"width": width, "params": sum(p.numel() for p in model.parameters()), "shape": vars(s),
           "dtype": "bf16", "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
           "decode_tokens": 32, "batch": 1, "timing": "synchronized wall clock; excludes prefill; includes logits and argmax",
           "contexts": {}}
    rng = random.Random(591)
    for ctx in (128, 2048):
        ids = torch.randint(0, s.vocab, (1, ctx+33), device="cuda")
        cache = model.allocate(1, ctx+32)
        model(ids[:, :ctx], cache=cache, last=True)
        if mixed:
            # Exact quotas, randomized within each fixed token block; path is known on CPU.
            sizes = (7, 11, 15)
            fast_steps = (8, 16, 24)
            conditions = [(0, 0), *((k, n) for k in sizes for n in (*fast_steps, 32))]
            times = {f"{k}/{n}": [] for k,n in conditions}
            for rep in range(6):
                order = conditions.copy()
                rng.shuffle(order)
                for k, n in order:
                    route = [s.middle(k)]*n + [s.middle(0)]*(32-n)
                    rng.shuffle(route)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for t, skip in enumerate(route):
                        model(ids[:, ctx+t:ctx+t+1], skip, cache, ctx+t, last=True).argmax(-1)
                    torch.cuda.synchronize()
                    if rep:
                        times[f"{k}/{n}"].append(1000*(time.perf_counter()-t0)/32)
            med = {key: statistics.median(vals) for key, vals in times.items()}
            doc["contexts"][ctx] = {"ms_per_token": times, "median_ms": med,
                                    "speedup": {key: med["0/0"]/v for key,v in med.items()}}
            print(width, ctx, doc["contexts"][ctx]["speedup"], flush=True)
            continue
        samples = {k: [] for k in SKIPS}
        for repeat in range(8):
            order = SKIPS.copy()
            rng.shuffle(order)
            for k in order:
                skip = s.middle(k)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for t in range(32):
                    model(ids[:, ctx+t:ctx+t+1], skip, cache, ctx+t, last=True).argmax(-1)
                torch.cuda.synchronize()
                if repeat:
                    samples[k].append(1000*(time.perf_counter()-start)/32)
        med = {k: statistics.median(x) for k,x in samples.items()}
        doc["contexts"][ctx] = {"ms_per_token": samples, "median_ms": med,
                                "speedup": {k: med[0]/med[k] for k in SKIPS},
                                "cache_bytes_allocated": sum(a.numel()*a.element_size() for pair in cache for a in pair)}
        print(width, ctx, med, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT/f"{'mixed' if mixed else 'width'}-{width}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(768,4096,5120))
    p.add_argument("--mixed",action="store_true")
    args=p.parse_args()
    run(args.width,args.mixed)
