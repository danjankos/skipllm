"""Time a real 64-wide pre-Reader gate and its exact decision replay at target widths."""
import random
import sys
import time

import numpy as np
import torch
from native_reader_dense_data import dump
from native_reader_model import ReaderLM,Shape
from native_reader_selector import OnlineRoute, Probe, ROOT


@torch.inference_mode()
def measure(width, site):
    torch.manual_seed(44793)
    rng=random.Random(9953)
    shape=Shape(width,width//128,width//512,32768)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        net=ReaderLM(shape,True).eval()
        torch.set_default_dtype(torch.float32)
    probe=Probe(width).cuda().eval()
    context,steps=2048,64
    def stream():
        return torch.randint(shape.vocab,(1,context+steps),device="cuda")
    cache=net.allocate(1,context+steps)
    scores=[]
    def observe(feature):
        scores.append(probe(feature.float()).item())
        return ()
    for _ in range(4):
        ids=stream()
        net(ids[:,:context],cache=cache,last=True,last_reader_only=True)
        for t in range(steps):
            net(ids[:,context+t:context+t+1],cache=cache,pos=context+t,last=True,router=observe)
    threshold=float(np.quantile(scores,.70))
    reps=[]
    short=shape.middle(15)
    for rep in range(8):
        ids=stream()
        net(ids[:,:context],cache=cache,last=True,last_reader_only=True)
        def decode(policy,mask=()):
            gate=OnlineRoute(probe,threshold,shape) if policy=="online" else None
            tokens=[]
            torch.cuda.synchronize()
            start=time.perf_counter()
            for t in range(steps):
                k=short if policy=="short" or (policy=="replay" and mask[t]) else ()
                out=net(ids[:,context+t:context+t+1],k,cache,context+t,last=True,router=gate)
                tokens.append(out.argmax(-1).item())
            torch.cuda.synchronize()
            return 1000*(time.perf_counter()-start)/steps,(gate.decisions if gate else []),tokens
        _,mask,pred=decode("online")
        times={}
        order=["full","short","online","replay"];rng.shuffle(order)
        for policy in order:
            ms,chosen,output=decode(policy,mask)
            times[policy]=ms
            if policy=="online":assert chosen==mask
            if policy in ("replay","online"):assert output==pred
        if rep:reps.append({"ms":times,"short":sum(mask)})
    totals={k:sum(x["ms"][k] for x in reps) for k in times}
    dump(ROOT/f"shape-{site}-{width}.json",{"width":width,"device":torch.cuda.get_device_name(),"steps_per_repeat":steps,
         "calibration_slots":len(scores),"threshold":threshold,"reps":reps,"architecture":"random target-width backbone and 64-hidden-unit probe; threshold fixed on separate input histories",
         "short_fraction":sum(x["short"] for x in reps)/(steps*len(reps)),
         "ms_per_token":{k:v/len(reps) for k,v in totals.items()},"speedup":{k:totals["full"]/v for k,v in totals.items()}})


if __name__=="__main__":measure(int(sys.argv[1]),sys.argv[2])
