"""Test longer programs and larger in-context state spaces after the two-hop gate."""
import argparse

import numpy as np
import torch

from native_reader_pointer import A, BAR, BOS, COLON, EOS, FINAL, P, S, ZERO, model, write_json
from native_reader_pointer_curriculum import ROOT

ALPHABET=np.array([*range(ZERO,ZERO+10),*range(66,72)]) # 0..9, a..f, one token each
TRANSFER=547309
N=128


def problem(layout, rounds, hard):
    rng=np.random.default_rng(TRANSFER)
    raw=rng.random((N,5,16))
    small=raw[:,:,:8].argsort(-1)
    if layout=="8":
        maps=small
    elif layout=="padded8":
        maps=np.concatenate((small,8+raw[:,:,8:].argsort(-1)),axis=2)
    else:
        maps=raw.argsort(-1)
    state=rng.integers(16,size=N)
    if layout!="16":
        state %= 8
    initial=state.copy()
    order=np.random.default_rng([TRANSFER,rounds]).random((N,rounds)).argsort(axis=1)
    ops=np.where(order < rounds//2,hard,1)
    prefix=[np.full((N,1),BOS)]
    for j in range(5):
        prefix.extend((np.full((N,1),A+j),ALPHABET[maps[:,j]]))
    prefix.extend((np.full((N,1),S),ALPHABET[state,None],np.full((N,1),P),ZERO+ops,np.full((N,1),COLON)))
    gold=[]
    for t in range(rounds):
        for j in range(hard):
            state=np.where(ops[:,t]>j,maps[np.arange(N),j,state],state)
        gold.append(state.copy())
    return np.concatenate(prefix,axis=1),np.column_stack(gold),initial,ops,maps


@torch.inference_mode()
def generate(net,skip,prefix,rounds):
    cap=2*rounds+11
    ids=torch.as_tensor(prefix,device="cuda")
    cache=net.allocate(len(ids),ids.size(1)+cap)
    ended=torch.zeros(len(ids),dtype=torch.bool,device="cuda")
    tokens=[]
    pos=0
    for _ in range(cap):
        next_id=net(ids,skip,cache,pos,True,last_reader_only=True)[:,0].argmax(-1)
        tokens.append(next_id)
        pos+=ids.size(1)
        ids=next_id[:,None]
        ended |= next_id==EOS
        if ended.all():
            break
    return torch.stack(tokens,1).cpu().numpy()


def run(arm,seed):
    net=model(arm,ROOT/f"{arm}-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15) if arm=="static21" else ()
    results={}
    first={}
    for layout in ("8","padded8","16"):
        for rounds in (8,24,48):
            for hard in (2,5):
                pre,gold,start,ops,maps=problem(layout,rounds,hard)
                emitted=generate(net,skip,pre,rounds)
                expected=ALPHABET[gold]
                records=[]
                for i,output in enumerate(emitted.tolist()):
                    stopped=EOS in output
                    body=output[:output.index(EOS)] if stopped else output
                    valid=set(ALPHABET[:(16 if layout=="16" else 8)].tolist())
                    finals=[b for a,b in zip(body,body[1:]) if a==FINAL and b in valid]
                    states=[b for a,b in zip(body,body[1:]) if a==BAR and b in valid]
                    records.append([int(bool(finals and finals[-1]==expected[i,-1])),
                                    int(states==expected[i].tolist()),int(stopped),int(start[i]==gold[i,-1])])
                results[f"{layout}/{rounds}/{hard}"]=records
        pre,_,start,_,maps=problem(layout,8,2)
        state=start
        first[layout]={}
        for j in range(5):
            state=maps[np.arange(N),j,state]
            ids=np.column_stack((pre,np.full(N,BAR)))
            ids[:,-10:-2]=ZERO+j+1  # eight instructions precede colon and the first bar
            with torch.inference_mode():
                pred=net(torch.as_tensor(ids,device="cuda"),skip,last=True,last_reader_only=True)[:,0].argmax(-1).cpu().numpy()
            first[layout][str(j+1)]=(pred==ALPHABET[state]).astype(int).tolist()
    write_json(ROOT/"transfer"/f"{arm}-{seed}.json",{"device":torch.cuda.get_device_name(),"maps":N,
                "columns":["final","trace","stopped","return_start"],"cases":results,"first_digits":first})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.arm,a.seed)
