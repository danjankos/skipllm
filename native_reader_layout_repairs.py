"""Remove a single source of error on identical scattered/reordered prompts."""
import argparse
import numpy as np
import torch

from native_reader_layout import ROOT, TEST
from native_reader_layout_eval import generate, problem, score
from native_reader_pointer import A, BAR, BOS, S, ZERO, model, write_json


def transform(prefix,mode):
    rows=[]
    for row in prefix.tolist():
        marks=sorted((row.index(A+j),j) for j in range(5))
        end=row.index(S)
        blocks=[]
        for k,(a,j) in enumerate(marks):
            b=marks[k+1][0] if k+1<5 else end
            values=row[a+1:b]
            if mode=="compact":values=[v for v in values if ZERO<=v<ZERO+8]
            blocks.append((j,[A+j,*values]))
        if mode=="sort":
            blocks.sort()
        rows.append([BOS,*sum((b for _,b in blocks),[]),*row[end:]])
    return np.array(rows)


def run(seed):
    net=model("static21",ROOT/"both"/f"static21-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15)
    p,gold,start,ops,maps=problem(TEST,256,"scattered-order",24,2)
    modes={}
    for mode in ("free","echo","first","sort","compact"):
        pre=transform(p,mode) if mode in ("sort","compact") else p
        given=np.empty((len(p),0),int)
        if mode in ("echo","first"):
            given=np.column_stack((np.full(len(p),BAR),ZERO+start))
        if mode=="first":
            given=np.column_stack((given,np.full(len(p),BAR),ZERO+gold[:,0]))
        rec=[]
        for i in range(0,len(p),64):
            sl=slice(i,i+64)
            out=generate(net,skip,np.column_stack((pre[sl],given[sl])),61-given.shape[1])
            rec.extend(score(np.column_stack((given[sl],out)),True,gold[sl],start[sl],ops[sl],maps[sl]))
        modes[mode]=rec
    write_json(ROOT/"probe"/f"repairs-{seed}.json",{"device":torch.cuda.get_device_name(),"records":modes})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args().seed)
