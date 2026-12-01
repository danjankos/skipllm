"""Matched first-chain endpoints when intermediate states are emitted or supplied."""
import argparse
import numpy as np
import torch

from native_reader_pointer import BAR, ZERO, make_batch, model, write_json
from native_reader_pointer_curriculum import HINT, LOOKUP, ROOT, TEST_SPLIT


@torch.inference_mode()
def score(net, skip, prefix, gold_steps):
    """Free-generate all delimiters/digits, then separately score with gold intermediates."""
    n,h = gold_steps.shape
    pre = torch.as_tensor(prefix,device="cuda")
    cache = net.allocate(n,pre.size(1)+2*h)
    generated = []
    pos = 0
    ids = pre
    for j in range(2*h):
        nxt=net(ids,skip,cache,pos,True,last_reader_only=True)[:,0].argmax(-1)
        generated.append(nxt)
        pos += ids.size(1)
        ids=nxt[:,None]
    trajectory=torch.stack(generated,dim=1).cpu().numpy()
    expect=np.tile([BAR,ZERO],(n,h))
    expect[:,1::2]=ZERO+gold_steps
    forced=torch.as_tensor(np.column_stack((prefix,expect[:,:-1])),device="cuda")
    pred=net(forced,skip,last=True,last_reader_only=True)[:,0].argmax(-1).cpu().numpy()
    return {"free_last":((trajectory[:,-1]==expect[:,-1]) & (trajectory[:,-2]==BAR)).astype(int).tolist(),
            "free_all":(trajectory==expect).all(axis=1).astype(int).tolist(),
            "gold_intermediates":(pred==expect[:,-1]).astype(int).tolist()}


def run(arm,seed):
    folder=ROOT/f"{arm}-{seed}"
    net=model(arm,folder/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15) if arm=="static21" else ()
    out={}
    for h in (2,3,5):
        prefix,_,_,_,maps,start=make_batch(TEST_SPLIT,0,256,8,h)
        state=start
        trace=[]
        for j in range(h):
            state=maps[np.arange(len(maps)),j,state]
            trace.append(state)
        gold=np.column_stack(trace)
        for kind in ("unhinted","hinted","named"):
            ids=prefix.copy()
            ids[:,49:-1]=ZERO+1
            if kind=="unhinted":
                ids[:,49]=ZERO+h
                steps=gold[:,-1:]
            elif kind=="hinted":
                ids[:,49:49+h-1]=HINT
                ids[:,49+h-1]=ZERO+h
                steps=gold
            else:
                ids[:,48]=LOOKUP
                ids[:,49:49+h]=ZERO+np.arange(1,h+1)
                steps=gold
            perbatch=[score(net,skip,ids[i:i+64],steps[i:i+64]) for i in range(0,len(ids),64)]
            out[f"{h}/{kind}"]={k:sum((p[k] for p in perbatch),[]) for k in perbatch[0]}
    write_json(ROOT/"eval"/"curriculum"/folder.name/"hints.json",
               {"device":torch.cuda.get_device_name(),"same_maps":256,"first_chain":out})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    run(args.arm,args.seed)
