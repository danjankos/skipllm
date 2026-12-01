"""Control B1 latency against the equally trained 21-layer no-echo recipes."""
import argparse
import time
import numpy as np
import torch

from native_reader_layout import ROOT, TEST
from native_reader_layout_eval import canonicalize, generate, problem, score
from native_reader_pointer import model, write_json


def run(seed,site):
    nets={recipe:model("static21",ROOT/recipe/f"static21-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
          for recipe in ("fixed","echo","layout","both")}
    rng=np.random.default_rng(713543)
    ids=rng.choice(256,size=16,replace=False)
    rows=[]
    for layout in ("fixed","scattered-order"):
        p,gold,start,ops,maps=problem(TEST,256,layout,24,2)
        def answer(recipe,prompt):
            if layout!="fixed" and recipe in ("fixed","echo"):
                prompt=canonicalize(prompt)
            net=nets[recipe]
            return generate(net,net.s.middle(15),prompt,59+2*(recipe in ("echo","both")))
        for name in nets:answer(name,p[:1])
        for repeat in range(2):
            for i in rng.permutation(ids):
                for recipe in rng.permutation(list(nets)):
                    sl=slice(i,i+1)
                    torch.cuda.synchronize()
                    begin=time.perf_counter()
                    tokens=answer(recipe,p[sl])
                    torch.cuda.synchronize()
                    ms=1000*(time.perf_counter()-begin)
                    item=score(tokens,recipe in ("echo","both"),gold[sl],start[sl],ops[sl],maps[sl])[0]
                    rows.append({"layout":layout,"repeat":repeat,"id":int(i),"recipe":str(recipe),"ms":ms,
                                 "correct":item[0],"tokens":item[-1]})
    write_json(ROOT/"speed"/f"shallow-{site}-{seed}.json",{"device":torch.cuda.get_device_name(),"timing":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--site",required=True)
    a=p.parse_args()
    run(a.seed,a.site)
