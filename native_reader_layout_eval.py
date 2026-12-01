"""Free-running tests on matched maps with independent changes to public serialization."""
import argparse
import hashlib

import numpy as np
import torch

from native_reader_layout import DEV, ROOT, TEST, render
from native_reader_pointer import A, BAR, BOS, COLON, EOS, FINAL, P, S, ZERO, model, write_json
from native_reader_pointer_transfer import ALPHABET

MAIN=("fixed","order","pad16","scattered","scattered-order","reverse-scattered-order")
CASES=[(layout,24,2) for layout in (*MAIN,"true16")]
CASES.extend((layout,r,h) for layout in ("fixed","scattered-order") for r,h in ((8,2),(48,2),(24,5)))


def problem(split,count,layout,rounds,hard):
    rng=np.random.default_rng(split)
    raw=rng.random((count,5,16))
    wide=layout=="true16"
    maps=raw.argsort(-1) if wide else raw[:,:,:8].argsort(-1)
    start=rng.integers(16,size=count)
    if not wide:
        start%=8
    ops=np.where(np.random.default_rng([split,rounds]).random((count,rounds)).argsort(1)<rounds//2,hard,1)
    pieces=[np.full((count,1),BOS)]
    for j in range(5):
        pieces.extend((np.full((count,1),A+j),ALPHABET[maps[:,j]]))
    pieces.extend((np.full((count,1),S),ALPHABET[start,None],np.full((count,1),P),ZERO+ops,np.full((count,1),COLON)))
    pre=np.concatenate(pieces,1)
    if not wide:
        widths=(0,0,0,0,0) if layout in ("fixed","order") else (8,)*5 if layout=="pad16" else (1,6,3,8,4)
        pre=render(pre,maps,layout,widths,np.random.default_rng([split,53013]))
    state=start.copy()
    gold=[]
    for step in range(rounds):
        for j in range(hard):
            state=np.where(ops[:,step]>j,maps[np.arange(count),j,state],state)
        gold.append(state.copy())
    return pre,np.column_stack(gold),start,ops,maps


def canonicalize(prefix):
    """Canonical eight-state input reconstructed from public tokens only."""
    rows=[]
    for row in prefix.tolist():
        boundaries=sorted((row.index(A+j),j) for j in range(5))
        end=row.index(S)
        tables=[None]*5
        for i,(at,j) in enumerate(boundaries):
            until=boundaries[i+1][0] if i+1<len(boundaries) else end
            values=[v for v in row[at+1:until] if ZERO<=v<ZERO+8]
            if sorted(values)!=list(range(ZERO,ZERO+8)):
                raise ValueError("Bad eight-state table")
            tables[j]=[A+j,*values]
        rows.append([BOS,*sum(tables,[]),*row[end:]])
    return np.array(rows)


@torch.inference_mode()
def generate(net,skip,prefix,cap):
    ids=torch.as_tensor(prefix,device="cuda")
    cache=net.allocate(len(ids),ids.size(1)+cap)
    finished=torch.zeros(len(ids),dtype=torch.bool,device="cuda")
    pos=0
    out=[]
    for _ in range(cap):
        nxt=net(ids,skip,cache,pos,True,last_reader_only=True)[:,0].argmax(-1)
        out.append(nxt)
        pos+=ids.size(1)
        ids=nxt[:,None]
        finished|=nxt==EOS
        if finished.all():
            break
    return torch.stack(out,dim=1).cpu().numpy()


def score(outputs,echo,gold,start,ops,maps):
    valid={int(v):i for i,v in enumerate(ALPHABET[:maps.shape[2]])}
    records=[]
    for i,body in enumerate(outputs.tolist()):
        stopped=EOS in body
        if stopped:
            body=body[:body.index(EOS)]
        finals=[valid[b] for a,b in zip(body,body[1:]) if a==FINAL and b in valid]
        states=[valid[b] for a,b in zip(body,body[1:]) if a==BAR and b in valid]
        copied=bool(echo and states and states[0]==start[i])
        previous=states[0] if echo and states else start[i]
        if echo:
            states=states[1:]
        local=0
        for t,state in enumerate(states[:gold.shape[1]]):
            v=previous
            for j in range(ops[i,t]):v=maps[i,j,v]
            local+=int(state==v)
            previous=state
        records.append([int(bool(finals and finals[-1]==gold[i,-1])),
                        int(states==gold[i].tolist() and (copied or not echo)),
                        int(bool(states and states[0]==gold[i,0])),int(copied),int(stopped),int(bool(finals)),
                        len(states),local,min(len(states),gold.shape[1]),len(body)+int(stopped)])
    return records


def run(a):
    is_echo=a.recipe in ("echo","both")
    base=ROOT/"cross-train"/a.replication if a.replication else ROOT
    folder=base/a.recipe/f"{a.arm}-{a.seed}"
    net=model(a.arm,folder/f"step-{a.step}.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15) if a.arm=="static21" else ()
    split,count=(TEST,256) if a.test else (DEV,96)
    cases=CASES if a.test else [(layout,24,2) for layout in ("fixed","scattered-order")]
    result={}
    for layout,r,h in cases:
        pre,gold,start,ops,maps=problem(split,count,layout,r,h)
        records=[]
        for b in range(0,count,128):
            s=slice(b,b+128)
            out=generate(net,skip,pre[s],2*r+11+2*is_echo)
            records.extend(score(out,is_echo,gold[s],start[s],ops[s],maps[s]))
        result[f"{layout}/{r}/{h}"]={"records":records,"input_tokens":pre.shape[1],
                                    "target_hash":hashlib.sha256(gold.astype("u1").tobytes()).hexdigest(),
                                    "copy_start":int((start==gold[:,-1]).sum())}
    write_json(folder/("test.json" if a.test else f"dev-{a.step}.json"),{"device":torch.cuda.get_device_name(),
        "split":split,"maps":count,"echo":is_echo,"columns":["final","trace_including_echo","first_update","echo","stopped",
        "has_final","emitted_states","local_correct","local_count","output_tokens"],"cases":result})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("recipe")
    p.add_argument("arm")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--step",type=int,default=4608)
    p.add_argument("--test",action="store_true")
    p.add_argument("--replication",choices=["rtx4090","mi250"])
    run(p.parse_args())
