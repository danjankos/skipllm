"""Task-level free generation under exact per-token short-path quotas on a shared-KV decoder."""
import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from native_reader_data import RUN as BASE,EOS,BOS,task_row
from native_reader_dense_data import RUN,dump
from native_reader_model import Shape,ReaderLM
from native_reader_eval import generate
from native_reader_train import bpb


def oracle_design(step):
    secondary=RUN/"oracle-replication-design.json"
    return secondary if step>5120 and secondary.exists() else RUN/"oracle-design.json"


def register(replication=False):
    old=json.loads((BASE/"eval.json").read_text())["tasks"]
    cfg=json.loads((RUN/"data.json").read_text())
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    seed=174197 if replication else 931547
    rng=random.Random(seed)
    prior=json.loads((RUN/"oracle-design.json").read_text())["fresh"] if replication else {}
    fresh={}
    for name,previous in old.items():
        seen={x["prompt"] for x in [*previous,*prior.get(name,[])]}
        samples=[]
        while len(samples)<96:
            kind,_,length=name.partition("-")
            p,a=task_row(rng,kind,True,int(length or 0))
            if p in seen: continue
            seen.add(p)
            ids=[BOS]+tok.encode(p).ids
            assert ids[1:]+tok.encode(" "+a).ids==tok.encode(p+" "+a).ids
            samples.append({"prompt":p,"ids":ids,"answer":a})
        fresh[name]=samples
    file=RUN/("oracle-replication-design.json" if replication else "oracle-design.json")
    if file.exists(): raise FileExistsError(file)
    dump(file,{"fresh":fresh,"p":cfg["oracle_p"],"k":[11,15],"seed":seed,
               "cohort":"separate quota for each task; round(p*all live generated tokens) cumulatively at every timestep",
               "loss_score":"shallow minus full NLL of canonical digit token at the current position on the actual generated history; beyond canonical length use EOS",
               "entropy_score":"entropy of shallow logits, lower goes short; diagnostic runtime computes both paths",
               "canonical":"DP upper bound for exact canonical tokens including EOS at fixed reference-slot budget; alternate numeric surface forms counted only by free generation",
               "decisions":"report gained/lost correct vs elastic full as well as accuracy; no inferred serving selector"})


def load(arm,step):
    folder=RUN/arm
    weights=folder/f"step-{step}.safetensors"
    marker=folder/"done.json"
    if marker.exists():
        info=json.loads(marker.read_text())
        if info["steps"]==step:
            with weights.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==info["weights_sha256"]
    net=ReaderLM(Shape(),arm!="dense").to(device="cuda",dtype=torch.bfloat16).eval()
    net.load_state_dict(load_file(str(weights)))
    return net


def parse(ids,tok,ended):
    text=tok.decode(ids,skip_special_tokens=False)
    match=re.match(r"^\s*(-?\d+)(?=\s|[.;]|$)",text)
    value=int(match[1]) if match and (ended or match.end()<len(text)) else None
    return text,value


@torch.inference_mode()
def baseline(arm,step,fresh=False):
    net=load(arm,step)
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    old=json.loads((BASE/"eval.json").read_text())
    groups=json.loads(oracle_design(step).read_text())["fresh"] if fresh else old["tasks"]
    out={}
    if fresh and arm!="dense":
        ids=torch.tensor(groups["passkey-512"][0]["ids"][:523],device="cuda")[None]
        caches=[net.allocate(1,ids.shape[1]) for _ in range(2)]
        for cache in caches: net(ids[:,:516],cache=cache,last=True)
        checks=[]
        for pos,k in enumerate((15,0,11,15,0),516):
            ref=net(ids[:,pos:pos+1],cache=caches[0],pos=pos,last=True)
            other=net(ids[:,pos:pos+1],net.s.middle(k),caches[1],pos,last=True)
            equal=all(torch.equal(l[:,:,:pos+1],r[:,:,:pos+1]) for ll,rr in zip(*caches) for l,r in zip(ll,rr))
            assert equal and (k or torch.equal(ref,other))
            checks.append({"step":pos,"skip":k,"cache_equal":equal,"logits_equal":torch.equal(ref,other)})
        dump(RUN/arm/f"recovery-{step}.json",checks)
    for k in ([0] if arm=="dense" or (not fresh and step<5120) else [0,11,15]):
        result={}
        for name,items in groups.items():
            rows=generate(net,tok,items,net.s.middle(k))
            result[name]={"correct":sum(r["correct"] for r in rows),"n":len(rows),"outputs":rows}
        out[k]={"tasks":result,"bpb":bpb(net,old["c4"],net.s.middle(k))}
    dump(RUN/arm/f"eval-{step}-{'fresh' if fresh else 'dev'}.json",out)
    print(arm,step,{k:{t:u["correct"] for t,u in v["tasks"].items()} for k,v in out.items()},flush=True)


@torch.inference_mode()
def text_paths(arm,step):
    net=load(arm,step)
    held=json.loads((BASE/"eval.json").read_text())["c4"]
    vals={k:bpb(net,held,net.s.middle(k)) for k in (0,11,15)}
    dump(RUN/arm/f"text-{step}.json",vals)


def buckets(items):
    sizes=defaultdict(list)
    for i,r in enumerate(items): sizes[len(r["ids"])].append(i)
    return [(n,ix[j:j+16]) for n,ix in sorted(sizes.items()) for j in range(0,len(ix),16)]


@torch.inference_mode()
def canonical(net,tok,items,k,quota):
    """At fixed gold prefixes every Reader path has independent predictions at each slot."""
    feasible=[None]*len(items)
    for length,ix in buckets(items):
        tails=[tok.encode(" "+items[i]["answer"]).ids+[EOS] for i in ix]
        ids=torch.tensor([items[i]["ids"] for i in ix],device="cuda")
        cache=net.allocate(len(ix),length+max(map(len,tails)))
        outcomes=[[] for _ in ix]
        for t in range(max(map(len,tails))):
            pos=0 if t==0 else length+t-1
            full=net(ids,cache=cache,pos=pos,last=True)[:,-1].argmax(-1).tolist()
            short=net(ids,net.s.middle(k),cache,pos,last=True)[:,-1].argmax(-1).tolist()
            feed=[]
            for j,tail in enumerate(tails):
                y=tail[t] if t<len(tail) else EOS
                if t<len(tail): outcomes[j].append((full[j]==y,short[j]==y))
                feed.append(y)
            ids=torch.tensor(feed,device="cuda")[:,None]
        for i,tail,flags in zip(ix,tails,outcomes):
            feasible[i]={"length":len(tail),"reachable":all(f or s for f,s in flags),
                         "min_short":sum(not f and s for f,s in flags),"max_short":sum(s for f,s in flags),
                         "full_correct":all(f for f,s in flags)}
    dp=np.array([0],dtype=int)
    for r in feasible:
        length=r["length"]
        nxt=np.full(len(dp)+length,-1000)
        for n in range(length+1):
            reward=int(r["reachable"] and r["min_short"]<=n<=r["max_short"])
            np.maximum(nxt[n:n+len(dp)],dp+reward,out=nxt[n:n+len(dp)])
        dp=nxt
    return {"canonical_slots":len(dp)-1,"examples":feasible,
            "max_correct":{str(p):int(dp[math.floor(p*(len(dp)-1)+.5)]) for p in quota}}


@torch.inference_mode()
def exact_numeric(net, tok, items, k, quota):
    """Exhaust the two greedy choices on every realized history, including alternate numeric strings."""
    catalog=[]
    for r in items:
        prompt=torch.tensor([r["ids"]],device="cuda")
        length=prompt.shape[1]
        cache=net.allocate(1,length+8)
        leaves={}
        example={"nodes":0}
        def walk(prefix,counts):
            example["nodes"]+=1
            t=len(prefix)
            ids=prompt if not t else torch.tensor([[prefix[-1]]],device="cuda")
            pos=0 if not t else length+t-1
            f=net(ids,cache=cache,pos=pos,last=True).argmax(-1).item()
            s=net(ids,net.s.middle(k),cache,pos,last=True).argmax(-1).item()
            choices={f:counts}
            choices[s]=choices.get(s,0)|(counts<<1)
            for token,possible in choices.items():
                tail=prefix+(token,)
                if token!=EOS and len(tail)<8:
                    # Descendants write strictly later slots. Before exploring a sibling,
                    # its next forward overwrites the current slot and ignores stale suffixes.
                    walk(tail,possible)
                    continue
                ended=token==EOS
                _,val=parse(list(tail[:-1] if ended else tail),tok,ended)
                hit=int(val==int(r["answer"]))
                for n in range(len(tail)+1):
                    if possible & (1<<n):
                        key=(len(tail),n)
                        leaves[key]=max(hit,leaves.get(key,0))
                        if n==0:
                            example.update(full_correct=hit,full_steps=len(tail))
            return
        walk((),1)
        example["leaves"]=[[t,n,h] for (t,n),h in sorted(leaves.items())]
        catalog.append(example)

    # Lexicographic objective: maximize solved items, then keep as many previously
    # correct items as possible, then use the shortest total completion length.
    scale=len(items)+1
    dp=np.array([[0]],dtype=np.int32)
    for example in catalog:
        limit=max(t for t,n,h in example["leaves"])
        new=np.full((dp.shape[0]+limit,dp.shape[1]+limit),-1000000,dtype=np.int32)
        for t,n,h in example["leaves"]:
            dest=new[t:t+dp.shape[0],n:n+dp.shape[1]]
            increment=h*(scale+example["full_correct"])
            np.maximum(dest,dp+increment,out=dest)
        dp=new
    frontier={}
    for p in quota:
        lengths=np.arange(dp.shape[0])
        shorts=np.floor(p*lengths+.5).astype(int)
        candidates=dp[lengths,shorts]
        t=int(candidates.argmax())
        score=int(candidates[t])
        assert score>=0
        frontier[str(p)]={"max_correct":score//scale,"retained_full_correct":score%scale,
                          "total_generated_slots":t,"short_slots":int(shorts[t])}
    return {"batch":1,"cap":8,"samples":catalog,"frontier":frontier,
            "full_correct":sum(x["full_correct"] for x in catalog),"full_slots":sum(x["full_steps"] for x in catalog)}


@torch.inference_mode()
def route_prefill(net,items,k):
    groups=buckets(items)
    caches=[]
    # Caches store only the fixed Writer prefix and its bank. Both probe logits always see
    # the same realized history. A second forward overwrites only the same current KV slot.
    predicts={}
    for length,ix in groups:
        ids=torch.tensor([items[i]["ids"] for i in ix],device="cuda")
        c=net.allocate(len(ix),length+8)
        f=net(ids,cache=c,last=True)[:,-1].float()
        s=net(ids,net.s.middle(k),cache=c,last=True)[:,-1].float()
        caches.append(c)
        for j,i in enumerate(ix): predicts[i]=(f[j],s[j])
    return groups,caches,predicts


@torch.inference_mode()
def routed(net,tok,items,k,p,method,prefill=None):
    groups,caches,predicts=prefill if prefill is not None else route_prefill(net,items,k)
    # Routes overwrite the next cache slot before reading it; a previous route's
    # suffix never enters inference. The logits stored for the prompt stay fixed.
    ref=[tok.encode(" "+r["answer"]).ids+[EOS] for r in items]
    sequences=[[] for _ in items]
    stopped=set()
    counts=Counter()
    short_counts=[0]*len(items)
    tie=np.random.default_rng(4747).permutation(len(items)).tolist()
    for t in range(8):
        active=sorted(predicts)
        f=torch.stack([predicts[i][0] for i in active])
        s=torch.stack([predicts[i][1] for i in active])
        tgt=torch.tensor([ref[i][t] if t<len(ref[i]) else EOS for i in active],device="cuda")
        if method=="loss":
            fs=f.log_softmax(-1).gather(1,tgt[:,None])[:,0]
            ss=s.log_softmax(-1).gather(1,tgt[:,None])[:,0]
            score=(fs-ss).tolist()
        else:
            logp=s.log_softmax(-1)
            score=(-(logp.exp()*logp).sum(-1)).tolist()
        need=math.floor(p*(counts["live"]+len(active))+.5)-counts["short"]
        assert 0<=need<=len(active)
        fast=set(sorted(range(len(active)),key=lambda j:(score[j],tie[active[j]]))[:need])
        pred_f,pred_s=f.argmax(-1).tolist(),s.argmax(-1).tolist()
        for j,i in enumerate(active):
            shortcut=j in fast
            value=pred_s[j] if shortcut else pred_f[j]
            alive_on_ref=sequences[i]==ref[i][:t]
            counts["on_reference"]+=alive_on_ref
            counts["live"]+=1
            counts["short"]+=shortcut
            if t==0:
                counts["first_slots"]+=1
                counts["short_first_slots"]+=shortcut
                counts["short_first_changes_token"]+=shortcut and pred_s[j]!=pred_f[j]
            counts["short_on_reference"]+=shortcut and alive_on_ref
            short_counts[i]+=shortcut
            if t<len(ref[i]) and tok.id_to_token(ref[i][t]).isdigit():
                counts["numeric_slots"]+=1
                counts["short_numeric_slots"]+=shortcut
            sequences[i].append(value)
            if value==EOS: stopped.add(i)
        if len(stopped)==len(items) or t==7: break
        predicts={}
        for (length,ix),cache in zip(groups,caches):
            if all(i in stopped for i in ix): continue
            ids=torch.tensor([[sequences[i][-1]] for i in ix],device="cuda")
            f=net(ids,cache=cache,pos=length+t,last=True)[:,-1].float()
            s=net(ids,net.s.middle(k),cache,length+t,last=True)[:,-1].float()
            for j,i in enumerate(ix):
                if i not in stopped: predicts[i]=(f[j],s[j])
    results=[]
    for i,seq in enumerate(sequences):
        ended=i in stopped
        text,val=parse(seq[:-1] if ended else seq,tok,ended)
        results.append({"text":text,"value":val,"correct":val==int(items[i]["answer"]),"eos":ended,
                        "short":short_counts[i],"steps":len(seq)})
    assert counts["short"]==math.floor(p*counts["live"]+.5)
    return {"n":len(items),"correct":sum(x["correct"] for x in results),"counts":counts,"outputs":results}


def oracle(arm,step,kind,k,method):
    net=load(arm,step)
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    reg=json.loads(oracle_design(step).read_text())
    rows=reg["fresh"][kind]
    folder=RUN/"oracle"/f"{arm}-{step}"
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f"{kind}-{k}-{method}.json"
    if path.exists(): return
    if method in ("exact","canonical"):
        fn=exact_numeric if method=="exact" else canonical
        dump(path,fn(net,tok,rows,k,reg["p"]))
    else:
        result={}
        for p in reg["p"]:
            result[str(p)]=routed(net,tok,rows,k,p,method)
        dump(path,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("register")
    m=sub.add_parser("eval")
    m.add_argument("arm");m.add_argument("step",type=int);m.add_argument("--fresh",action="store_true")
    m=sub.add_parser("text")
    m.add_argument("arm");m.add_argument("step",type=int)
    m=sub.add_parser("oracle")
    for key in ("arm","step","kind","k","method"):m.add_argument(key,type=int if key in ("step","k") else str)
    a=p.parse_args()
    if a.command=="register": register()
    elif a.command=="eval": baseline(a.arm,a.step,a.fresh)
    elif a.command=="text": text_paths(a.arm,a.step)
    else: oracle(a.arm,a.step,a.kind,a.k,a.method)
