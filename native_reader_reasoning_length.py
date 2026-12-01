"""Compare compact answers with minimal explicit traces on unseen table compositions."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from native_reader_closed_book import SKIP
from native_reader_dense_train import store_weights
from native_reader_pointer import model, write_json

ROOT = Path("results/native-reader/reasoning-length")
BOS, EOS, COMPACT, SCRATCH, QUERY, BEGIN, RESULT, STOP = range(8)
TABLE = 8
OP = 12
ROW = 24
STATE = 64
STATES = 16
SPLITS = {"train": 63613, "probe": 504839, "cal": 534287, "test": 976183}
OPERATIONS = np.array([(start, hops) for hops in (1, 2, 3) for start in range(4 - hops)])


def setting(index, split, layout):
    if split != "train" or index > 1280:
        return [.33, .47, .20]
    if index > (640 if layout=="keyed" else 384):
        return [.50, .50, 0.]
    return [1., 0., 0.]


def run_root(seed, layout):
    return ROOT/f"s{seed}" if layout=="positional" else ROOT/f"{layout}-s{seed}"


def batch(seed, index, size, split, scratch, queries=6, layout="positional"):
    rng = np.random.default_rng([SPLITS[split], seed, index, queries])
    rows = np.arange(size)[:,None]
    if layout=="arithmetic":
        starts = rng.integers(10,size=(size,queries))
    else:
        states = STATES if layout=="positional" else 8
        table = rng.random((size, 3, states)).argsort(axis=-1)
        starts = rng.random((size, states)).argsort(axis=-1)[:, :queries]
    hops = rng.choice([1,2,3], size=starts.shape, p=setting(index,split,layout))
    first = (rng.random(starts.shape)*(4-hops)).astype(int)
    command = np.where(hops==1, first, np.where(hops==2, 3+first, 5))
    if layout=="arithmetic":
        inputs = rng.integers(10,size=(*starts.shape,3))
        op = np.minimum(first[:,:,None]+np.arange(3),2)
        previous=starts
        trace=[]
        for k in range(3):
            value = inputs[:,:,k]
            outcome = np.choose(op[:,:,k],[previous+value,previous*value,previous-value])
            previous = np.where(hops>k,outcome%10,previous)
            trace.append(previous)
        trace=np.stack(trace,axis=-1)
        payload=np.concatenate(((STATE+starts)[...,None],(OP+command)[...,None],STATE+inputs),axis=-1)
        prefix=np.column_stack((np.full(size,BOS),np.full(size,SCRATCH if scratch else COMPACT),
                                np.full(size,QUERY),payload.reshape(size,-1),np.full(size,BEGIN)))
    else:
        previous = starts
        trace = []
        for step in range(3):
            current = table[rows,np.minimum(first+step,2),previous]
            previous = np.where(hops>step,current,previous)
            trace.append(previous)
        trace = np.stack(trace, axis=-1)
        table_width = states if layout=="positional" else 2*states
        if layout=="keyed":
            # The same token denotes a node when it is a key, a query, or an answer.
            # Nodes in successive stages have disjoint identities.
            starts = starts + states*first
            stage = np.minimum(first[:,:,None]+np.arange(1,4),(first+hops)[:,:,None])
            trace = trace + states*stage
        prompt_len = 2 + 3*(table_width+1) + 2 + 2*queries
        prefix = np.full((size,prompt_len),BOS,dtype=np.int64)
        prefix[:,1] = SCRATCH if scratch else COMPACT
        for i in range(3):
            start = 2+i*(table_width+1)
            prefix[:,start] = TABLE+i
            if layout=="positional":
                prefix[:,start+1:start+1+states] = STATE+table[:,i]
            else:
                prefix[:,start+1:start+1+table_width:2] = STATE+i*states+np.arange(states)
                prefix[:,start+2:start+1+table_width:2] = STATE+(i+1)*states+table[:,i]
        prefix[:,-2*queries-2] = QUERY
        prefix[:,-2*queries-1:-1:2] = STATE+starts
        prefix[:,-2*queries:-1:2] = OP+command
        prefix[:,-1] = BEGIN

    lengths = np.full(starts.shape,6) + (hops-1 if scratch else 0)
    begins = np.cumsum(lengths,axis=1) - lengths
    totals = lengths.sum(axis=1)
    answer = np.full((size,int(totals.max())+1),-1,dtype=np.int64)
    roles = np.zeros_like(answer)
    answer[rows,begins] = ROW+np.arange(queries)[None,:]
    answer[rows,begins+1] = STATE+starts
    answer[rows,begins+2] = OP+command
    answer[rows,begins+lengths-3] = RESULT
    answer[rows,begins+lengths-2] = STATE+trace[:,:,-1]
    roles[rows,begins+lengths-2] = np.where(hops==1,1,2)
    answer[rows,begins+lengths-1] = STOP
    if scratch:
        for i in range(2):
            real_rows,columns = np.where(hops>i+1)
            at = begins[real_rows,columns]+3+i
            answer[real_rows,at] = STATE+trace[real_rows,columns,i]
            roles[real_rows,at] = 3
    answer[np.arange(size),totals] = EOS
    return prefix,answer,roles,hops


@torch.inference_mode()
def dev_scores(net, arm, seed, layout):
    paths = (0,15) if arm=="elastic" else (SKIP[arm],)
    results = {}
    for scratch in (False,True):
        prompt,answer,roles,_ = batch(seed,0,192,"cal",scratch,layout=layout)
        for skip in paths:
            counts = np.zeros(5,dtype=int)
            for lo in range(0,len(prompt),32):
                sl = slice(lo,lo+32)
                suffix = answer[sl]
                ids = np.concatenate((prompt[sl],np.maximum(suffix,0)),axis=1)
                tokens = torch.from_numpy(ids[:,:-1]).cuda()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    predicted = net(tokens,net.s.middle(skip))[:,prompt.shape[1]-1:].argmax(-1)
                ok = predicted.cpu().numpy()==suffix
                fields = (roles[sl]==1)|(roles[sl]==2)
                hard = roles[sl]==2
                counts += [ok[fields].sum(), fields.sum(), ok[hard].sum(), hard.sum(),
                           (ok|~fields).all(axis=1).sum()]
            results[f"{'scratch' if scratch else 'compact'}/{skip}"] = dict(
                zip(("values","values_total","hard","hard_total","all_values"),map(int,counts)))
    return results


def train(a):
    out=run_root(a.seed,a.layout)/a.arm
    out.mkdir(exist_ok=True,parents=True)
    logfile=out/f"train-{a.start}-{a.steps}.jsonl"
    if logfile.exists():
        raise FileExistsError(logfile)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    checkpoint=out/f"step-{a.start}.safetensors" if a.start else None
    net=model(a.arm,checkpoint).cuda()
    skip=net.s.middle(SKIP[a.arm])
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.04,fused=True)
    timer=time.monotonic()
    real_tokens=tensor_tokens=deep_targets=answer_targets=0
    for step in range(a.start+1,a.steps+1):
        scratch = step % 2 == 1
        queries = 3 if step%4<2 else 6
        prefix,answer,roles,_ = batch(a.seed,step,a.batch,"train",scratch,queries,a.layout)
        ids = torch.from_numpy(np.concatenate((prefix,np.maximum(answer,0)),axis=1)).cuda()
        start = prefix.shape[1]-1
        weights = (answer>=0)*np.choose(roles,[1.,7.,7.,4.]).astype(np.float32)
        weights = torch.from_numpy(weights).cuda()
        routing=None
        if a.arm=="elastic":
            rng=np.random.default_rng([634013,step,a.seed])
            chance=np.where((roles==2)&~np.bool_(scratch),.96,.16)
            deep=rng.random(roles.shape)<chance
            deep_targets += (deep&(answer>=0)).sum()
            routing=torch.from_numpy(np.pad(deep,((0,0),(start,0)))).cuda()
        answer_targets += (answer>=0).sum()
        real_tokens += prefix.size+(answer>=0).sum()-len(prefix)
        tensor_tokens += ids[:,:-1].numel()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=net(ids[:,:-1],skip,deep_positions=routing)[:,start:]
            loss=(F.cross_entropy(logits.flatten(0,1),ids[:,start+1:].flatten(),reduction="none")
                  .view_as(weights)*weights).sum()/weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        warmup = min((step-a.start)/64,1.)
        opt.param_groups[0]["lr"]=a.lr*warmup
        opt.step()
        if step==1 or step%128==0 or step==a.steps:
            rec=dict(step=step,loss=round(loss.item(),4),seconds=round(time.monotonic()-timer,2))
            if step%512==0 or step==a.steps:
                rec["dev192"]=dev_scores(net,a.arm,a.seed,a.layout)
            with logfile.open("a") as log:
                log.write(json.dumps(rec)+"\n")
            print(rec,flush=True)
        if step==a.steps or step%1024==0:
            store_weights(net,out/f"step-{step}.safetensors")
    write_json(out/f"done-{a.steps}.json",dict(arm=a.arm,seed=a.seed,steps=a.steps,start=a.start,batch=a.batch,
        lr=a.lr,layout=a.layout,params=sum(p.numel() for p in net.parameters()),host=os.uname().nodename,
        device=torch.cuda.get_device_name(),elapsed=time.monotonic()-timer,real_tokens=int(real_tokens),
        tensor_tokens=int(tensor_tokens),logged_deep_targets=int(deep_targets),
        answer_targets=int(answer_targets),metrics=rec["dev192"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=SKIP)
    p.add_argument("seed",type=int)
    p.add_argument("--steps",type=int,default=3072)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--layout",choices=("positional","keyed","arithmetic"),default="positional")
    train(p.parse_args())
