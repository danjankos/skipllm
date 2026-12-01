"""Paired final answers and measured single-request latency under a causal Reader gate."""
import hashlib
import random
import time

import torch
from tokenizers import Tokenizer

from native_reader_data import RUN as BASE, EOS
from native_reader_dense_data import dump
from native_reader_eval import generate
from native_reader_oracle import parse
from native_reader_selector import ROOT,TASKS,OnlineRoute,items,load_probe,model,read


@torch.inference_mode()
def request(net, tok, prompt_ids, policy, probe=None, threshold=None, rates=None, seed=0,
            replay=None, optimize=True):
    # Each request owns its cache. Both full and routed prefill write all prompt positions.
    ids=prompt_ids
    cache=net.allocate(1,ids.shape[1]+8)
    route=OnlineRoute(probe,threshold,net.s) if policy=="online" else None
    short=net.s.middle(15)
    decisions=[]
    rng=random.Random(seed)
    out=[]
    pos=0
    for t in range(8):
        if policy=="online": skip=()
        elif policy=="replay":skip=short if replay[t] else ()
        elif policy=="random":skip=short if rng.random()<.7 else ()
        elif policy=="matched":skip=short if rng.random()<rates[t] else ()
        else:skip=short if policy=="short" else ()
        logits=net(ids,skip,cache,pos,last=True,router=route,last_reader_only=optimize)
        decisions.append(route.decisions[-1] if route else bool(skip))
        y=logits[0,-1].argmax().reshape(1,1)
        token=y.item()
        out.append(token)
        if token==EOS:break
        pos+=ids.shape[1]
        ids=y
    ended=out[-1]==EOS
    _,value=parse(out[:-1] if ended else out,tok,ended)
    return {"value":value,"tokens":out,"short":decisions,"eos":ended}


def seed_for(row, seed):
    return int.from_bytes(hashlib.blake2s(row["prompt"].encode(),digest_size=8).digest(),"big")^seed


def structure_dev(arm):
    net=model(arm); tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    old=read(BASE/"eval.json")["tasks"]
    out={}
    for k in (0,15):
        out[k]={}
        for task in TASKS:
            pred=generate(net,tok,old[task],net.s.middle(k))
            out[k][task]=sum(v["correct"] for v in pred)
    dump(ROOT/f"dev-{arm}.json",out)


def evaluate(arm, task, group, confirmation=False):
    net=model(arm); tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    rows=items("confirm" if confirmation else "test",task)
    folder=ROOT/"confirmation" if confirmation else ROOT
    folder.mkdir(exist_ok=True)
    output={}
    learned=group!="static"
    probe,theta=load_probe(arm) if learned else (None,None)
    rates=read(ROOT/f"probe-{arm}.json")["calibration"][task]["slot_rates"] if learned else None
    policies=["online","random","matched"] if learned else ["full","short"]
    for policy in policies:
        output[policy]=[]
        for row in rows:
            prompt=torch.tensor([row["ids"]],device="cuda")
            res=request(net,tok,prompt,policy,probe,theta,rates,seed_for(row,78794))
            res["correct"]=res["value"]==int(row["answer"])
            output[policy].append(res)
    dump(folder/f"{group}-{arm}-{task}.json",output)


def latency(arm,task,site,confirmation=False):
    net=model(arm); tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    probe,theta=load_probe(arm)
    rows=items("confirm" if confirmation else "test",task)[:24]
    folder=ROOT/"confirmation" if confirmation else ROOT
    folder.mkdir(exist_ok=True)
    ids=[torch.tensor([r["ids"]],device="cuda") for r in rows]
    rng=random.Random(5361)
    records=[]
    for x in ids[:3]:
        request(net,tok,x,"full")
        request(net,tok,x,"online",probe,theta)
    for i,x in enumerate(ids):
        reference=request(net,tok,x,"online",probe,theta)
        trials=[]
        for rep in range(3):
            order=["full","short","online","replay","original"]
            rng.shuffle(order)
            times={}
            for policy in order:
                torch.cuda.synchronize()
                start=time.perf_counter()
                res=request(net,tok,x,policy,probe,theta,replay=reference["short"],optimize=policy!="original")
                torch.cuda.synchronize()
                times[policy]=1000*(time.perf_counter()-start)
                if policy in ("online","replay"):assert res==reference
            trials.append(times)
        records.append({"index":i,"repeat_ms":trials,"short":reference["short"],"output":reference["value"]})
    dump(folder/f"latency-{arm}-{site}-{task}.json",{"device":torch.cuda.get_device_name(),"torch":str(torch.__version__),
         "protocol":"B1 cache allocation through EOS and numeric extraction, prompt IDs on device; paired randomized three repeats",
         "records":records})


def best_static_latency(task,site):
    static=model("usual")
    adaptive=model("full-only")
    probe,theta=load_probe("full-only")
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    rng=random.Random(6194)
    rows=items("confirm",task)[:24]
    inputs=[torch.tensor([row["ids"]],device="cuda") for row in rows]
    for ids in inputs[:3]:
        request(static,tok,ids,"short")
        request(adaptive,tok,ids,"online",probe,theta)
    pairs=[]
    for ids in inputs:
        repeats=[]
        for rep in range(3):
            order=["static","online"]
            rng.shuffle(order)
            times={}
            for policy in order:
                torch.cuda.synchronize()
                start=time.perf_counter()
                if policy=="static":request(static,tok,ids,"short")
                else:request(adaptive,tok,ids,"online",probe,theta)
                torch.cuda.synchronize()
                times[policy]=1000*(time.perf_counter()-start)
            repeats.append(times)
        pairs.append(repeats)
    dump(ROOT/"confirmation"/f"cross-latency-{site}-{task}.json",pairs)


@torch.inference_mode()
def verify():
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    net=model("initial")
    checks=[]
    for task in TASKS:
        for row in items("cal",task)[:6]:
            ids=torch.tensor([row["ids"]],device="cuda")
            caches=[net.allocate(1,len(row["ids"])+8) for _ in range(2)]
            a=net(ids,cache=caches[0],last=True)
            b=net(ids,cache=caches[1],last=True,last_reader_only=True)
            n=ids.shape[1]
            identical=all(torch.equal(v[:,:,:n],w[:,:,:n]) for u1,u2 in zip(*caches) for v,w in zip(u1,u2))
            assert identical
            for j,k in enumerate((15,0,15,0)):
                y=a[0,-1].argmax().reshape(1,1)
                a=net(y,cache=caches[0],pos=n+j,last=True)
                b=net(y,cache=caches[1],pos=n+j,last=True,last_reader_only=True,
                      router=lambda x:net.s.middle(k))
                assert all(torch.equal(v[:,:,:n+j+1],w[:,:,:n+j+1]) for u1,u2 in zip(*caches) for v,w in zip(u1,u2))
                if not k:assert torch.equal(a,b)
            full=request(net,tok,ids,"full")
            original=request(net,tok,ids,"original",optimize=False)
            checks.append({"task":task,"same_answer":full["value"]==original["value"],"same_tokens":full["tokens"]==original["tokens"]})
    dump(ROOT/"implementation-checks.json",checks)


if __name__=="__main__":
    import sys
    cmd,*args=sys.argv[1:]
    if cmd=="cross-latency":best_static_latency(*args)
    elif cmd=="dev":structure_dev(*args)
    elif cmd in ("static","online"):evaluate(*args,cmd)
    elif cmd in ("static2","online2"):evaluate(*args,cmd[:-1],confirmation=True)
    elif cmd in ("latency","latency2"):latency(*args,confirmation=cmd.endswith("2"))
    elif cmd=="verify":verify()
    else:raise ValueError(cmd)
