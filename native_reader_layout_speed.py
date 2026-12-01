"""Interleaved batch-one timings including parsing, echoed tokens and the two-prefill baseline."""
import argparse
import time

import numpy as np
import torch

from native_reader_layout import ROOT, TEST
from native_reader_layout_eval import canonicalize, generate, problem, score
from native_reader_pointer import model, write_json
from native_reader_pointer_curriculum import ROOT as OLD
from native_reader_pointer_known_start import initialized

PATHS=("native21","native36","normalized21","prior21","prior36")


def run(seed,site):
    nets={}
    for path,folder,arm in (("native21",ROOT/"both","static21"),("native36",ROOT/"both","full36"),
                            ("normalized21",ROOT/"echo","static21"),("prior21",OLD,"static21"),("prior36",OLD,"full36")):
        net=model(arm,folder/f"{arm}-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
        nets[path]=(net,net.s.middle(15) if arm=="static21" else ())

    def decode(path,layout,p):
        net,skip=nets[path]
        if path in ("normalized21","prior21","prior36") and layout!="fixed":
            p=canonicalize(p)
        if path=="prior21":
            return initialized(net,p,24)
        echo=path in ("native21","native36","normalized21")
        return generate(net,skip,p,2*24+11+2*echo)

    rng=np.random.default_rng(713543)
    ids=rng.choice(256,size=16,replace=False)
    records=[]
    paired_quality={}
    for layout in ("fixed","scattered-order"):
        p,gold,start,ops,maps=problem(TEST,256,layout,24,2)
        for path in PATHS:
            echo=path in ("native21","native36","normalized21")
            per=[]
            for i in range(0,len(p),128):
                sl=slice(i,i+128)
                out=decode(path,layout,p[sl])
                per.extend(score(out,echo,gold[sl],start[sl],ops[sl],maps[sl]))
            paired_quality[layout+"/"+path]=per
            decode(path,layout,p[:1])
        for repeat in range(2):
            for i in rng.permutation(ids):
                for path in rng.permutation(PATHS):
                    echo=path in ("native21","native36","normalized21")
                    sl=slice(i,i+1)
                    torch.cuda.synchronize()
                    begin=time.perf_counter()
                    out=decode(path,layout,p[sl])
                    torch.cuda.synchronize()
                    ms=1000*(time.perf_counter()-begin)
                    scores=score(out,echo,gold[sl],start[sl],ops[sl],maps[sl])[0]
                    records.append({"layout":layout,"id":int(i),"repeat":repeat,"path":str(path),"ms":ms,
                                    "correct":scores[0],"tokens":scores[-1]})
    write_json(ROOT/"speed"/f"{site}-{seed}.json",{"device":torch.cuda.get_device_name(),
               "weights_resident":True,"timing":records,"quality":paired_quality})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--site",required=True)
    a=p.parse_args()
    run(a.seed,a.site)
