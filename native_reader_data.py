"""Create one ordered training stream and held-out byte-denominated language and task probes."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results/native-reader"
SOURCE = ROOT.parent / "moetodense/data/c4/en"
BOS, EOS = 0, 1
TASKS = ("arithmetic", "tracking", "passkey")
SEED = 4619


def source_docs(valid=False):
    for p in sorted(SOURCE.glob("c4-validation*" if valid else "c4-train*")):
        with gzip.open(p, "rt") as f:
            for line in f:
                yield json.loads(line)["text"]


def example(rng, task, length=0):
    if task == "arithmetic":
        a,b,c = (rng.randrange(10,100) for _ in range(3))
        return f"Compute {a} + {b} - {c}. Answer:", str(a+b-c)
    if task == "tracking":
        names = ["x","y","z"]
        vals = dict(zip(names, rng.sample(range(10,100), 3)))
        pieces = [f"{k}={v}" for k,v in vals.items()]
        for _ in range(3):
            i,j = rng.sample(names,2)
            if rng.randrange(2):
                pieces.append(f"swap {i},{j}")
                vals[i],vals[j] = vals[j],vals[i]
            else:
                pieces.append(f"{i}={j}")
                vals[i] = vals[j]
        q = rng.choice(names)
        return "Track: "+"; ".join(pieces)+f". Read {q}. Answer:", str(vals[q])
    keys = rng.sample(["red","blue","green","gold","gray","teal","pink","black"],3)
    vals = rng.sample(range(100,1000),3)
    n = length or rng.choice([4,8,12,20,28])
    filler = [rng.choice(("day","air","lake","road","hill","tree","stone","sky")) for _ in range(n)]
    for at,k,v in sorted(zip(rng.sample(range(n),3),keys,vals), reverse=True):
        filler.insert(at, f"{k}:{v}")
    i = rng.randrange(3)
    return "Log: "+" ".join(filler)+f". Key {keys[i]}? Answer:", str(vals[i])


def split_prompt(prompt):
    return int.from_bytes(hashlib.blake2s(prompt.encode(),digest_size=4).digest(),"big") % 20


def task_row(rng, task, held, length=0):
    while True:
        p,a = example(rng,task,length)
        if (split_prompt(p) == 0) == held:
            return p,a


def prepare(steps, batch, seq):
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN/"design.json").exists():
        raise FileExistsError("Registered stream already exists")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    import itertools
    trainer = trainers.BpeTrainer(vocab_size=4096, special_tokens=["<|bos|>","<|end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
    tok.train_from_iterator(itertools.islice(source_docs(),6000),trainer=trainer)
    tok.save(str(RUN/"tokenizer.json"))
    assert tok.token_to_id("<|bos|>")==BOS and tok.token_to_id("<|end|>")==EOS and tok.get_vocab_size()==4096
    rng=random.Random(SEED)
    n=steps*batch*(seq+1)
    dest=np.lib.format.open_memmap(RUN/"stream.npy",mode="w+",shape=(n,),dtype=np.uint16)
    cursor=0
    counts={"c4":0,**dict.fromkeys(TASKS,0)}
    docs=source_docs()
    while cursor<n:
        texts=[]
        kinds=[]
        for _ in range(256):
            # Truncating C4 at 256 tokens and the task-specific lengths gives roughly
            # half natural text and half structured tasks by token count.
            kind=rng.choices(("c4",*TASKS),weights=(1,3,2,2))[0]
            if kind=="c4":
                text=next(docs)[:1800]
            else:
                prompt,answer=task_row(rng,kind,False)
                text=prompt+" "+answer
            texts.append(text)
            kinds.append(kind)
        for item,kind in zip(tok.encode_batch(texts),kinds):
            ids=[BOS]+item.ids[:seq-2]+[EOS]
            amount=min(len(ids),n-cursor)
            dest[cursor:cursor+amount]=ids[:amount]
            counts[kind]+=amount
            cursor+=amount
            if cursor==n:
                break
    dest.flush()
    held=[]
    for text in source_docs(True):
        text=text[:360]
        if "<|end|>" in text or "<|bos|>" in text: continue
        ids=tok.encode(text).ids
        if 40<=len(ids)<=seq-1 and tok.decode(ids)==text:
            held.append({"ids":ids,"bytes":len(text.encode())})
        if len(held)==128: break
    assert len(held)==128
    held_rng=random.Random(55178)
    tests={}
    for kind,length in (("arithmetic",0),("tracking",0),("passkey",16),("passkey",128),("passkey",512)):
        seen=set()
        group=[]
        while len(group)<96:
            prompt,ans=task_row(held_rng,kind,True,length)
            if prompt not in seen:
                group.append({"prompt":prompt,"answer":ans,"ids":[BOS]+tok.encode(prompt).ids})
                seen.add(prompt)
        tests[kind+(f"-{length}" if length else "")]=group
    (RUN/"eval.json").write_text(json.dumps({"c4":held,"tasks":tests}))
    names=("stream.npy","tokenizer.json","eval.json")
    sha={}
    for name in names:
        with (RUN/name).open("rb") as f: sha[name]=hashlib.file_digest(f,"sha256").hexdigest()
    design={"steps":steps,"batch":batch,"seq":seq,"input_tokens":steps*batch*seq,"stream_tokens":n,
            "counts":counts,"data_seed":SEED,"model_seed":12891,"drop_seed":4381,
            "width":768,"depth":36,"writer_layers":18,"final_layers":3,"train_skip_lengths":[0,0,0,4,7,9,11,13],
            "eval_skip_lengths":[0,7,11,13,15],"primary_skip":11,"sha256":sha,
            "eval":"C4 validation, per-byte NLL; unseen synthetic prompts; 96 per task; exact greedy number",
            "c4_sources":[p.name for p in sorted(SOURCE.glob("*.gz"))]}
    (RUN/"design.json").write_text(json.dumps(design,indent=2))
    print(design,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=1024)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--seq",type=int,default=256)
    a=p.parse_args()
    prepare(a.steps,a.batch,a.seq)
