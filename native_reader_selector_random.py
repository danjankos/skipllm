"""Repeat the task/slot-matched stochastic control on tracking with common B1 prefixes."""
import sys
import random
import torch
from tokenizers import Tokenizer

from native_reader_selector import BASE,ROOT,model,items,read
from native_reader_selector_eval import seed_for
from native_reader_oracle import parse
from native_reader_data import EOS
from native_reader_dense_data import dump


@torch.inference_mode()
def run(arm,confirmation=False):
    task="tracking"
    rates=read(ROOT/f"probe-{arm}.json")["calibration"][task]["slot_rates"]
    net=model(arm)
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    seeds=[78794+11351*i for i in range(32)]
    matrix=[]
    for row in items("confirm" if confirmation else "test",task):
        prompt=torch.tensor([row["ids"]],device="cuda")
        length=prompt.shape[1]
        cache=net.allocate(1,length+8)
        choices=[]
        for seed in seeds:
            rng=random.Random(seed_for(row,seed))
            choices.append([rng.random()<p for p in rates])
        predictions=[None]*len(seeds)
        def walk(prefix,indices):
            t=len(prefix)
            ids=prompt if t==0 else torch.tensor([[prefix[-1]]],device="cuda")
            pos=0 if t==0 else length+t-1
            groups={}
            for use in (False,True):
                active=[i for i in indices if choices[i][t]==use]
                if active:
                    skip=net.s.middle(15) if use else ()
                    y=net(ids,skip,cache,pos,last=True,last_reader_only=True)[0,-1].argmax().item()
                    groups.setdefault(y,[]).extend(active)
            for y,active in groups.items():
                tail=prefix+[y]
                if y!=EOS and len(tail)<8:
                    walk(tail,active)
                else:
                    value=parse(tail[:-1] if y==EOS else tail,tok,y==EOS)[1]
                    for idx in active:predictions[idx]=value
        walk([],list(range(len(seeds))))
        matrix.append(predictions)
    folder=ROOT/"confirmation" if confirmation else ROOT
    dump(folder/f"matched-seeds-{arm}.json",{"task":task,"seeds":seeds,"predicted":matrix})


if __name__=="__main__":run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=="--confirm")
