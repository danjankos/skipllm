"""Contingency stream: matched counterfactual questions, equal per-family numerical supervision."""
import argparse
import json
import multiprocessing as mp
import random
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from native_reader_data import RUN as BASE,BOS,EOS,task_row,split_prompt
from native_reader_dense_data import RUN as PRIMARY,dump

BATCH,SEQ,SHARD_ROWS,SHARDS=48,1024,1536,80
FAMILIES=(1,)*12+(2,)*6+(3,)*9+(4,)*9+(5,)*9+(0,)*3
SHARE=(0.,.30,.10,.15,.15,.15)
PIECES=re.compile(r" ?[a-zA-Z]+| ?[^\w\s\d]+|\d|\s")
PAIRS=re.compile(r"(red|blue|green|gold|gray|teal|pink|black):(\d{3})")


def triplet(rng,family):
    while True:
        if family==1:
            a,b,c=rng.randrange(10,100),rng.randrange(10,100),rng.randrange(11,99)
            docs=[(f"Compute {a} + {b} - {v}. Answer:",str(a+b-v)) for v in (c-1,c,c+1)]
        elif family==2:
            p,v=task_row(rng,"tracking",False)
            # Use the same state updates and three different final variable reads.
            before=p.split(". Read ")[0]
            ops=before.removeprefix("Track: ").split("; ")
            state={}
            for op in ops:
                if op.startswith("swap "):
                    a,b=op[5:].split(",");state[a],state[b]=state[b],state[a]
                else:
                    a,b=op.split("=");state[a]=int(b) if b.isdigit() else state[b]
            docs=[(before+f". Read {a}. Answer:",str(state[a])) for a in "xyz"]
        else:
            length=rng.choice({3:(4,8,12,16,24),4:(48,96,128,144),5:(256,320,448,512)}[family])
            p,_=task_row(rng,"passkey",False,length)
            prefix=p.rsplit(". Key ",1)[0]
            entries=PAIRS.findall(prefix)
            assert len(entries)==3
            docs=[(prefix+f". Key {key}? Answer:",value) for key,value in entries]
        if all(split_prompt(p)!=0 for p,v in docs):
            rng.shuffle(docs)
            return docs


def shard(job):
    folder,idx,round_id=job
    folder=Path(folder)
    f=folder/f"shard-{idx:03}.npz"
    if f.exists():return idx
    bank=np.load(PRIMARY/"c4.npy",mmap_mode="r")
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    @lru_cache(maxsize=16384)
    def piece(s):return tok.encode(s).ids
    def encode(s):return [v for t in PIECES.findall(s) for v in piece(t)]
    rng=random.Random(702713+round_id*193377+idx*11939)
    x=np.empty((SHARD_ROWS,SEQ+1),np.uint16)
    tag=np.zeros_like(x,dtype=np.uint8)
    # Lower nibble identifies the family, upper bit doubles math last-digit / lookup first-digit loss.
    for i in range(0,SHARD_ROWS,3):
        family=FAMILIES[i%BATCH]
        pos=[0,0,0]
        if not family:
            for j in range(3):
                at=rng.randrange(len(bank)-(SEQ+1))
                x[i+j]=bank[at:at+SEQ+1]
            continue
        while min(pos)<SEQ+1:
            active_family=family
            if family>=3 and min(pos)>0 and SEQ+1-min(pos)<(60 if family==3 else 270 if family==4 else 890):
                active_family=1
            docs=triplet(rng,active_family)
            for j,(p,a) in enumerate(docs):
                if pos[j]==SEQ+1:continue
                prompt=encode(p)
                reply=piece(" "+a)
                if i==0 and pos[j]==0:
                    assert prompt+reply==tok.encode(p+" "+a).ids
                ids=[BOS]+prompt+reply+[EOS]
                valid=min(len(ids),SEQ+1-pos[j])
                x[i+j,pos[j]:pos[j]+valid]=ids[:valid]
                if valid==len(ids):
                    digits=[k for k,v in enumerate(reply) if tok.id_to_token(v).isdigit()]
                    assert digits
                    for k in digits:
                        off=pos[j]+1+len(prompt)+k
                        boost=(active_family==1 and k==digits[-1]) or (active_family>=3 and k==digits[0])
                        tag[i+j,off]=active_family+(8 if boost else 0)
                pos[j]+=valid
    tmp=folder/f"part-{idx:03}.npz"
    np.savez(tmp,ids=x,tags=tag)
    tmp.replace(f)
    return idx


def main():
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("round_id",type=int);a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=True)
    with mp.get_context("fork").Pool(32) as pool:
        for i in pool.imap_unordered(shard,((str(a.folder),i,a.round_id) for i in range(SHARDS))):print("shard",i,flush=True)
    cfg=json.loads((PRIMARY/"data.json").read_text())
    cfg.pop("counts",None)
    cfg.update(primary_rows_per_batch=dict(arithmetic=12,tracking=6,short=9,medium=9,long=9,c4=3),
               data_seed=702713+a.round_id*193377,shard_seed_increment=11939,batch=BATCH,shard_rows=SHARD_ROWS,shards=SHARDS,steps=SHARD_ROWS*SHARDS//BATCH,
               tokens_new=SHARD_ROWS*SHARDS*SEQ,round_id=a.round_id,family_loss_shares=SHARE,
               loss="0.15 LM + family-balanced digit CE. Counterfactual triplets occupy separate examples; arithmetic last and retrieval first digit receive double weight.")
    dump(a.folder/"data.json",cfg)


if __name__=="__main__":main()
