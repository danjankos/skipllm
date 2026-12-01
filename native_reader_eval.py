"""Free-generate held-out numeric answers and verify cache restoration on a fixed history."""
import argparse
import hashlib
import json
import re
from collections import defaultdict

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from native_reader_data import EOS,RUN
from native_reader_model import ReaderLM,Shape
from native_reader_train import bpb,dump


@torch.inference_mode()
def generate(net, tokenizer, items, skip):
    # All examples in a batch have equal prompt length, so no padding positions enter the cache.
    buckets=defaultdict(list)
    for i,item in enumerate(items):
        buckets[len(item["ids"])].append(i)
    results=[None]*len(items)
    for length,indices in sorted(buckets.items()):
        for off in range(0,len(indices),16):
            ix=indices[off:off+16]
            ids=torch.tensor([items[i]["ids"] for i in ix],device="cuda")
            cache=net.allocate(len(ix),length+8)
            out=net(ids,skip,cache,0,last=True)
            generated=[]
            for j in range(8):
                token=out[:,-1].argmax(-1)
                generated.append(token)
                if j<7: out=net(token[:,None],skip,cache,length+j,last=True)
            for i,row in zip(ix,torch.stack(generated,1).tolist()):
                ended=EOS in row
                toks=row[:row.index(EOS)] if ended else row
                answer=tokenizer.decode(toks,skip_special_tokens=False)
                # A capped numerical prefix with no following boundary is incomplete.
                m=re.match(r"^\s*(-?\d+)(?=\s|[.;]|$)",answer)
                value=int(m[1]) if m and (ended or m.end()<len(answer)) else None
                results[i]={"text":answer,"value":value,"eos":ended,"correct":value==int(items[i]["answer"])}
    return results


@torch.inference_mode()
def invariance(net, ids):
    a=net.allocate(1,ids.shape[1])
    b=net.allocate(1,ids.shape[1])
    net(ids[:,:15],cache=a,last=True)
    net(ids[:,:15],cache=b,last=True)
    restored=[]
    for pos,k in enumerate([11,0,7,13,0],15):
        base=net(ids[:,pos:pos+1],cache=a,pos=pos,last=True)
        other=net(ids[:,pos:pos+1],net.s.middle(k),b,pos,last=True)
        for p,q in zip(a,b,strict=True):
            for left,right in zip(p,q,strict=True):
                assert torch.equal(left[:,:,:pos+1],right[:,:,:pos+1]),"history depends on route"
        if k==0:
            assert torch.equal(base,other),"full-depth logits did not restore"
            restored.append(pos)
    return {"cache_equal_steps":5,"identical_restored_logits_positions":restored}


@torch.inference_mode()
def run(arm,seed):
    folder=RUN/f"{arm}-{seed}"
    cfg=json.loads((RUN/"design.json").read_text())
    data=json.loads((RUN/"eval.json").read_text())
    with (folder/"weights.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads((folder/"training.json").read_text())["weights_sha256"]
    net=ReaderLM(Shape(),arm!="dense").to(device="cuda",dtype=torch.bfloat16).eval()
    net.load_state_dict(load_file(str(folder/"weights.safetensors")))
    tokenizer=Tokenizer.from_file(str(RUN/"tokenizer.json"))
    result={"arm":arm,"seed":seed,"paths":{}}
    if arm!="dense":
        result["restore"]=invariance(net,torch.tensor(data["c4"][0]["ids"][:24],device="cuda")[None])
    for k in ([0] if arm=="dense" else cfg["eval_skip_lengths"]):
        skip=net.s.middle(k)
        evaluation={"bpb":bpb(net,data["c4"],skip),"tasks":{}}
        for kind,items in data["tasks"].items():
            answers=generate(net,tokenizer,items,skip)
            evaluation["tasks"][kind]={"correct":sum(r["correct"] for r in answers),"n":len(items),"outputs":answers}
        result["paths"][k]=evaluation
        print(arm,seed,k,evaluation["bpb"],{t:v["correct"] for t,v in evaluation["tasks"].items()},flush=True)
        dump(folder/"eval-progress.json",result)
    dump(folder/"eval.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.arm,a.seed)
