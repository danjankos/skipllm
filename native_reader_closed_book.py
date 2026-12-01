"""Closed-book recall in long structured reports; every memory value is a single token."""
import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from native_reader_pointer import model, write_json
from native_reader_dense_train import store_weights

ROOT = Path("results/native-reader/closed-book")
SKIP = {"static21": 15, "static26": 10, "full36": 0, "elastic": 0}
BOS, EOS, REPORT, DRILL, BLANK, START, IS, STOP = range(8)
ATTR, STYLE, HI, LO, VALUE = 16, 24, 32, 2048, 1024
PREFIX = 14
FIELDS = 4


def order_splits(fields, boundaries):
    orders = np.array(list(itertools.permutations(range(8), fields)))
    orders = orders[np.random.default_rng(88931).permutation(len(orders))]
    return dict(zip(("train", "probe", "cal", "test"), np.split(orders, boundaries)))


ORDER_SPLITS = {4: order_splits(4, [1200, 1360, 1520]), 8: order_splits(8, [28800, 32640, 36480])}


def directory(n, seed, arm):
    return ROOT / f"n{n}-s{seed}" / arm


def table(n, seed):
    if not 1 <= n <= (VALUE-HI)*2048:
        raise ValueError("entity token range exhausted")
    return VALUE + np.random.default_rng([56371, seed]).integers(1024, size=(n, 8))


def batch(db, rng, size, split, drill=False, fields=4):
    """Return input+answer, prediction weights and roles (2=recall, 1=copy, 0=syntax)."""
    entity = rng.integers(len(db), size=size)
    rows = np.arange(size)[:, None]
    if drill:
        attrs = rng.random((size, 8)).argsort(axis=1)
        ids = np.zeros((size, 20), dtype=np.int64)
        ids[:, 1:4] = np.stack((np.full(size, DRILL), HI+entity//2048, LO+entity%2048), axis=1)
        ids[:, 4::2], ids[:, 5::2] = ATTR+attrs, db[entity[:, None], attrs]
        roles = np.zeros_like(ids[:, 1:])
        roles[:, 4::2] = 2
        return ids, (roles == 2).astype(np.float32), roles, entity
    orders = ORDER_SPLITS[fields][split]
    attrs = orders[rng.integers(len(orders), size=size)]
    if fields == 4:
        copied = np.arange(fields)[None, :] == rng.integers(fields, size=(size, 1))
    else:
        copied = np.zeros((size, fields), dtype=bool)
        copied[rows, rng.random((size, fields)).argsort(axis=1)[:, :2]] = True
    vals = db[entity[:, None], attrs]
    supplied = VALUE+rng.integers(1024, size=attrs.shape)
    style = rng.integers(2, size=size)
    prefix = 6 + 2 * fields
    ids = np.full((size, prefix+fields*4+1), BOS, dtype=np.int64)
    ids[:, 1:5] = np.stack((np.full(size,REPORT), HI+entity//2048, LO+entity%2048, STYLE+style), axis=1)
    ids[:, 5:prefix-1:2], ids[:, 6:prefix-1:2] = ATTR+attrs, np.where(copied, supplied, BLANK)
    ids[:, prefix-1] = START
    begin = prefix+4*np.arange(fields)[None, :]
    offset = 1+((attrs+style[:,None])%2)
    ids[rows,begin] = ATTR+attrs
    ids[rows,begin+offset] = np.where(copied, supplied, vals)
    ids[rows,begin+3-offset] = IS
    ids[rows,begin+3] = STOP
    ids[:, -1] = EOS
    roles = np.zeros_like(ids[:, 1:])
    roles[rows,begin+offset-1] = np.where(copied, 1, 2)
    weight = np.zeros(roles.shape, dtype=np.float32)
    weight[:, prefix-1:] = 1
    weight[roles == 2] = 6
    weight[roles == 1] = 3
    return ids, weight, roles, entity


@torch.inference_mode()
def metrics(net, arm, db, seed, count=256, split="cal", fields=4):
    prefix = 6 + 2 * fields
    result = {}
    for skipped in ([0,15] if arm=="elastic" else [SKIP[arm]]):
        scores = np.zeros(4, dtype=int)
        rng = np.random.default_rng([991, seed])
        for _ in range(count//32):
            ids, _, roles, _ = batch(db,rng,32,split,fields=fields)
            tokens = torch.from_numpy(ids).cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits = net(tokens[:,:-1],net.s.middle(skipped))
            ok = logits.argmax(-1).cpu().numpy() == ids[:,1:]
            scores += [ok[roles==2].sum(), ok[roles==1].sum(), ok[:,prefix-1:].all(1).sum(), ok[:,prefix-1:].sum()]
        result[str(skipped)] = dict(zip(("closed","copied","exact","tokens"),map(int,scores)))
    return result


def train(a):
    out=directory(a.entities,a.seed,a.arm)
    out.mkdir(parents=True,exist_ok=True)
    log=out/f"train-{a.start}-{a.steps}.jsonl"
    if log.exists():
        raise FileExistsError(log)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    db=table(a.entities,a.seed)
    net=model(a.arm,out/f"step-{a.start}.safetensors" if a.start else None).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.04,fused=True)
    timer=time.monotonic()
    params=sum(p.numel() for p in net.parameters())
    for step in range(a.start+1,a.steps+1):
        rng=np.random.default_rng([a.seed,19777,step])
        drill = step % 4 in (0, 1) if a.long_reports else step % 3 != 0
        fields = 8 if a.long_reports and step % 4 == 3 else 4
        ids,weights,roles,_=batch(db,rng,a.batch,"train",drill,fields)
        ids=torch.from_numpy(ids).cuda()
        weights=torch.from_numpy(weights).cuda()
        deep=None
        if a.arm=="elastic":
            deep=torch.from_numpy(rng.random(roles.shape)<np.where(roles==2,.93,.14)).cuda()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=net(ids[:,:-1],net.s.middle(SKIP[a.arm]),deep_positions=deep)
            loss=(F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten(),reduction="none").view_as(weights)*weights).sum()/weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.param_groups[0]["lr"]=a.lr*min((step-a.start)/48,1)
        opt.step()
        if step in (1,32) or step%128==0 or step==a.steps:
            rec=dict(step=step,loss=round(loss.item(),4),seconds=round(time.monotonic()-timer,2))
            if step%512==0 or step==a.steps:
                rec["dev256"]=metrics(net,a.arm,db,a.seed)
                if a.long_reports:
                    rec["dev256_long"]=metrics(net,a.arm,db,a.seed,fields=8)
            with log.open("a") as f:
                f.write(json.dumps(rec)+"\n")
            print(rec,flush=True)
        if step==a.steps or step%2048==0:
            store_weights(net,out/f"step-{step}.safetensors")
    write_json(out/f"done-{a.steps}.json",dict(arm=a.arm,entities=a.entities,seed=a.seed,steps=a.steps,start=a.start,
        batch=a.batch,learning_rate=a.lr,params=params,host=os.uname().nodename,device=torch.cuda.get_device_name(),
        elapsed=time.monotonic()-timer,metrics=rec["dev256"],long_metrics=rec.get("dev256_long")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm", choices=SKIP)
    p.add_argument("entities", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int,default=2048)
    p.add_argument("--start", type=int,default=0)
    p.add_argument("--batch", type=int,default=64)
    p.add_argument("--lr", type=float,default=.0003)
    p.add_argument("--long-reports",action="store_true")
    train(p.parse_args())
