"""Build a common, answer-weighted, high-density stream in 1024-token windows."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from native_reader_data import BOS, EOS, RUN as BASE, SOURCE, task_row

RUN = BASE/"high-density"
SEQ, BATCH, SHARD_ROWS, SHARDS = 1024, 96, 6144, 80
SEED = 193377
# Each batch has the same mix of row types. Variable-length records are packed within a row.
FAMILIES = ("arithmetic",)*28 + ("tracking",)*22 + ("pass-short",)*11 + ("pass-mid",)*11 + ("pass-long",)*14 + ("c4",)*10


def dump(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def c4_bank(tok):
    needed=(SHARDS*SHARD_ROWS//BATCH)*FAMILIES.count("c4")*(SEQ+1)
    path=RUN/"c4.npy"
    if path.exists(): return
    bank=np.lib.format.open_memmap(RUN/"c4-part.npy","w+",np.uint16,(needed,))
    pos=0
    texts=[]
    for fp in sorted(SOURCE.glob("c4-train*")):
        with gzip.open(fp,"rt") as f:
            for line in f:
                texts.append(json.loads(line)["text"])
                if len(texts)<128: continue
                for enc in tok.encode_batch(texts):
                    ids=[BOS,*enc.ids,EOS]
                    n=min(len(ids),needed-pos)
                    bank[pos:pos+n]=ids[:n]
                    pos+=n
                    if pos==needed:
                        bank.flush()
                        (RUN/"c4-part.npy").replace(path)
                        return
                texts.clear()
    raise RuntimeError("C4 source exhausted")


def synthetic_rows(job):
    """Tokenize in chunks and reuse fixed task vocabulary encodings via a word-level BPE cache."""
    from functools import lru_cache
    import re
    shard,seed=job
    final=RUN/f"shard-{shard:03}.npz"
    if final.exists(): return shard
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    rng=random.Random(seed+shard*11939)
    bank=np.load(RUN/"c4.npy",mmap_mode="r")
    count=SHARD_ROWS
    x=np.empty((count,SEQ+1),np.uint16)
    flags=np.zeros_like(x,np.uint8)
    census=Counter()
    @lru_cache(maxsize=16384)
    def piece(s):
        return tok.encode(s).ids
    # The tokenizer first splits individual digits and then applies byte-level word segmentation.
    # Caching complete pre-token pieces avoids running the BPE for millions of repeated values.
    def encode(s):
        ids=[]
        for part in re.findall(r" ?[a-zA-Z]+| ?[^\w\s\d]+|\d|\s",s):
            ids.extend(piece(part))
        return ids
    def make(kind):
        if kind.startswith("pass"):
            length=rng.choice({"pass-short":[4,8,12,16,24,28],"pass-mid":[48,64,96,128,144],
                               "pass-long":[192,256,320,448,512]}[kind])
            p,a=task_row(rng,"passkey",False,length)
        else:
            p,a=task_row(rng,kind,False)
        prompt=encode(p)
        tail=piece(" "+a)+[EOS]
        if sampled[0]<12:
            assert prompt==tok.encode(p).ids and prompt+tail[:-1]==tok.encode(p+" "+a).ids,(kind,p[:100])
            sampled[0]+=1
        return [BOS]+prompt+tail,len(tail)
    sampled=[0]
    for i in range(count):
        absolute=shard*count+i
        kind=FAMILIES[absolute%BATCH]
        if kind=="c4":
            j=(absolute//BATCH*10+(absolute%BATCH-(BATCH-10)))*(SEQ+1)
            x[i]=bank[j:j+SEQ+1]
            census["c4"]+=SEQ+1
            continue
        pos=0
        while pos<SEQ+1:
            # Keep long retrieval records whole; use short arithmetic in the spare space.
            family=kind if pos==0 or not kind.startswith("pass") or SEQ+1-pos>900 else "arithmetic"
            ids,tail=make(family)
            n=min(len(ids),SEQ+1-pos)
            x[i,pos:pos+n]=ids[:n]
            if n==len(ids): flags[i,pos+n-tail:pos+n]=1
            census[family]+=n
            pos+=n
    tmp=RUN/f"part-{shard:03}.npz"
    np.savez(tmp,ids=x,flags=np.packbits(flags,axis=1,bitorder="little"))
    tmp.replace(final)
    dump(RUN/f"shard-{shard:03}.json",dict(census))
    return shard


def prepare():
    RUN.mkdir(exist_ok=True)
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    c4_bank(tok)
    with mp.get_context("fork").Pool(40) as pool:
        for s in pool.imap_unordered(synthetic_rows,((i,SEED) for i in range(SHARDS)),chunksize=1):
            print("shard",s,flush=True)
    freq=Counter()
    for s in range(SHARDS): freq.update(json.loads((RUN/f"shard-{s:03}.json").read_text()))
    dump(RUN/"data.json",{"tokens_new":SHARDS*SHARD_ROWS*SEQ,"steps":SHARDS*SHARD_ROWS//BATCH,
         "batch":BATCH,"seq":SEQ,"shard_rows":SHARD_ROWS,"shards":SHARDS,"counts":freq,"data_seed":SEED,
         "loss":"0.25 LM over all labels + 0.75 synthetic numeric response plus EOS, global means",
         "starting_seed":12891,"pilot_tokens_each":3145728,"dense_gate":"at least 82/96 on arithmetic and each of three passkey lengths",
         "skip_choices":[0,0,0,4,7,9,11,13,15],"eval_skips":[0,11,15],"oracle_p":[0,.25,.45,.5,.6,.65,.7,.8,1]})
    verify_eval(tok)


def verify_eval(tok):
    data=json.loads((BASE/"eval.json").read_text())
    for tasks in data["tasks"].values():
        for r in tasks:
            assert r["ids"][1:]+tok.encode(" "+r["answer"]).ids==tok.encode(r["prompt"]+" "+r["answer"]).ids


if __name__=="__main__":
    prepare()
