"""Free generation and paired B1 timing with the first two generated tokens produced at full depth."""
import argparse
import time

import numpy as np
import torch

from native_reader_pointer import EOS, model, write_json
from native_reader_pointer_curriculum import ROOT
from native_reader_pointer_start_state import judge
from native_reader_pointer_transfer import problem

PATHS=("full36","static21","self-cut","handoff")


@torch.inference_mode()
def decode(nets, path, prompt, rounds):
    ids=torch.as_tensor(prompt,device="cuda")
    original=ids
    net=nets["static21" if path=="static21" else "full36"]
    cap=2*rounds+11
    capacity=ids.size(1)+cap
    cache=net.allocate(len(ids),capacity)
    skip=net.s.middle(15) if path=="static21" else ()
    ended=torch.zeros(len(ids),device="cuda",dtype=torch.bool)
    pieces=[]
    pos=0
    for j in range(cap):
        if j==2:
            if path=="self-cut":
                skip=net.s.middle(15)
            elif path=="handoff":
                net=nets["static21"]
                del cache
                cache=net.allocate(len(ids),capacity)
                ids=torch.cat((original,torch.stack(pieces,1)),dim=1)
                pos=0
                skip=net.s.middle(15)
        nxt=net(ids,skip,cache,pos,True,last_reader_only=True)[:,0].argmax(-1)
        pieces.append(nxt)
        pos+=ids.size(1)
        ids=nxt[:,None]
        ended |= nxt==EOS
        if ended.all():
            break
    return torch.stack(pieces,1).cpu().numpy()


def run(seed,device_label,timing_only):
    torch.set_num_threads(1)
    nets={arm:model(arm,ROOT/f"{arm}-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
          for arm in ("static21","full36")}
    results={}
    if not timing_only:
        for rounds in (8,24,48):
            for hard in (2,5):
                pre,gold,start,ops,maps=problem("8",rounds,hard)
                for path in PATHS:
                    outputs=decode(nets,path,pre,rounds)
                    results[f"{rounds}/{hard}/{path}"]=judge(outputs,gold,start,ops,maps)
    pre,gold,start,ops,maps=problem("8",24,2)
    rng=np.random.default_rng(58341)
    cases=rng.choice(len(pre),size=16,replace=False)
    for path in PATHS:
        decode(nets,path,pre[:1],24)
    timings=[]
    for repeat in range(2):
        for i in rng.permutation(cases):
            for path in rng.permutation(PATHS):
                torch.cuda.synchronize()
                begin=time.perf_counter()
                out=decode(nets,path,pre[i:i+1],24)
                torch.cuda.synchronize()
                dt=time.perf_counter()-begin
                correct=judge(out,gold[i:i+1],start[i:i+1],ops[i:i+1],maps[i:i+1])["final"]
                timings.append({"id":int(i),"repeat":repeat,"path":str(path),"ms":dt*1000,
                                "tokens":out.shape[1],"correct":correct})
    write_json(ROOT/"transfer"/f"handoff-{device_label}-{seed}.json",{"device":torch.cuda.get_device_name(),
        "seed":seed,"cases":results,"timing":timings,"weights_resident":True,"b1_timing_rounds":24})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--timing-only",action="store_true")
    a=p.parse_args()
    run(a.seed,a.label,a.timing_only)
