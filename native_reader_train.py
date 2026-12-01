"""Train three matched-from-scratch 36-layer LMs on the preregistered stream."""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from native_reader_data import RUN
from native_reader_model import ReaderLM, Shape


def dump(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


@torch.inference_mode()
def bpb(net, rows, skip=()):
    nll, size=0.,0
    for j in range(0,len(rows),8):
        part=rows[j:j+8]
        m=max(len(r["ids"]) for r in part)
        x=torch.zeros(len(part),m,device="cuda",dtype=torch.long)
        y=torch.full_like(x,-100)
        for i,r in enumerate(part):
            ids=torch.tensor(r["ids"],device="cuda")
            x[i,1:len(ids)]=ids[:-1]
            y[i,:len(ids)]=ids
            size+=r["bytes"]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=net(x,skip)
        nll+=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="sum").item()
    return nll/(size*math.log(2))


def train(arm,seed,device_index):
    cfg=json.loads((RUN/"design.json").read_text())
    for name in cfg["sha256"]:
        with (RUN/name).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==cfg["sha256"][name]
    folder=RUN/f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    if (folder/"training.json").exists(): raise FileExistsError("Finished training arm")
    s=Shape()
    torch.manual_seed(seed)
    net=ReaderLM(s,arm!="dense")
    net.init_weights()
    net.cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=0.0005,betas=(0.9,0.95),weight_decay=0.1,fused=True)
    rows=np.load(RUN/"stream.npy",mmap_mode="r").reshape(cfg["steps"],cfg["batch"],cfg["seq"]+1)
    held=json.loads((RUN/"eval.json").read_text())["c4"][:32]
    rng=random.Random(cfg["drop_seed"])
    history=[]
    histogram=Counter()
    loss_since=0.
    total_time=0.
    count=sum(p.numel() for p in net.parameters())
    base=bpb(net,held)
    print(arm,seed,count,"initial bpb",base,flush=True)
    for step in range(cfg["steps"]):
        k=rng.choice(cfg["train_skip_lengths"]) if arm=="elastic" else 0
        skip=s.middle(k,rng.randrange(s.layers-s.split-s.keep_tail-k+1)) if k else ()
        histogram[k]+=1
        start=time.perf_counter()
        tensor=torch.tensor(rows[step],device="cuda",dtype=torch.long)
        progress=step/max(1,cfg["steps"]-1)
        warm=min(1.,(step+1)/max(1,round(cfg["steps"]*.05)))
        cool=min(1.,max(0.,(progress-.8)/.2))
        optimizer.param_groups[0]["lr"]=0.0005*warm*(.55+.45*math.cos(math.pi*cool))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=net(tensor[:,:-1],skip)
            loss=F.cross_entropy(pred.reshape(-1,s.vocab),tensor[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        loss_since+=loss.item()
        total_time+=time.perf_counter()-start
        if step==0 or (step+1)%64==0:
            record={"step":step+1,"train_loss":loss_since/(1 if step==0 else 63 if step==63 else 64),
                    "train_seconds":total_time,"tokens_per_second":(step+1)*cfg["batch"]*cfg["seq"]/total_time}
            if (step+1) in (128,512,cfg["steps"]):
                record["full_c4_bpb_32"]=bpb(net,held)
            history.append(record)
            dump(folder/"progress.json",history)
            print(record,flush=True)
            loss_since=0.
    ckpt=folder/"weights.safetensors"
    tmp=ckpt.with_suffix(".tmp")
    save_file({k:v.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for k,v in net.state_dict().items()},str(tmp))
    tmp.replace(ckpt)
    with ckpt.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    dump(folder/"training.json",{"arm":arm,"seed":seed,"parameters":count,"input_tokens":cfg["input_tokens"],
         "gpu":torch.cuda.get_device_name(),"device_index":device_index,"torch":str(torch.__version__),
         "initial_c4_bpb_32":base,"trace":history,"training_seconds":total_time,
         "skip_length_batches":dict(histogram),"active_block_tokens":sum(v*(s.layers-k)*cfg["batch"]*cfg["seq"] for k,v in histogram.items()),
         "weights_sha256":sha,"lr":"5% warmup, 75% steady, 20% cosine to 10%; peak 5e-4"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=["dense","shared","elastic"])
    p.add_argument("seed",type=int)
    p.add_argument("device_index",type=int)
    a=p.parse_args()
    train(a.arm,a.seed,a.device_index)
