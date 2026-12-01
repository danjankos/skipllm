"""Diagnose report extraction and adapt an existing fact-recall checkpoint."""
import argparse
import json
import os
import time
from copy import deepcopy

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import native_reader_capacity as cap
from native_reader_dense_train import store_weights
from native_reader_pointer import write_json

BASE = cap.ROOT / "d192-n1000-s147"
OUT = BASE / "report-tuning"
EVAL_SEED = 430601


def load(checkpoint, arm):
    net=cap.model(arm,147)
    net.load_state_dict(load_file(str(checkpoint)))
    return net.cuda()


def schema_fields(ids, weights):
    ids=ids[:,cap.PREFIX:]
    rows,where=np.where((weights==3)|(weights==6))
    n=cap.REPORT_FIELDS
    return where.reshape(-1,n), ids[rows,where].reshape(-1,n), (weights[rows,where]==6).reshape(-1,n)


@torch.inference_mode()
def fixed_schema(net, ids, weights, use_given_values, skip):
    """Replay syntax derived from the prompt with predicted history at value slots."""
    rows = np.arange(len(ids))
    prefix = ids[:,:cap.PREFIX]
    attr = prefix[:,5:cap.PREFIX-1:2]-cap.ATTR
    shown = prefix[:,6:cap.PREFIX-1:2]
    offset = 1+(attr+prefix[:,4:5]-cap.STYLE)%2
    value_pos=4*np.arange(cap.REPORT_FIELDS)[None,:]+offset
    mask=np.zeros_like(weights,dtype=bool)
    mask[rows[:,None],value_pos] = (shown==cap.BLANK) if use_given_values else True
    # All forced items follow from the visible prompt. Blank values stay masked.
    layout = np.empty_like(weights,dtype=np.int64)
    layout[:,::4] = np.column_stack((attr+cap.ATTR,np.full(len(rows),cap.EOS)))
    layout[:,3::4] = cap.STOP
    layout[rows[:,None],4*np.arange(cap.REPORT_FIELDS)[None,:]+3-offset] = cap.IS
    layout[rows[:,None],value_pos] = shown
    if not np.array_equal(layout[~mask],ids[:,cap.PREFIX:][~mask]):
        raise ValueError("forced labels differ from the prompt-derived schema")
    lab=torch.from_numpy(layout).cuda()
    free=torch.from_numpy(mask).cuda()
    inputs=torch.from_numpy(prefix).cuda()
    cache=net.allocate(len(inputs),ids.shape[1])
    predictions=[]
    for step in range(layout.shape[1]):
        if step:
            inputs=token[:,None]
        pos=0 if step==0 else cap.PREFIX+step-1
        logits=net(inputs,skip,cache=cache,pos=pos,last=True,last_reader_only=True)[:,0]
        token=torch.where(free[:,step],logits.argmax(-1),lab[:,step])
        predictions.append(token)
    return torch.stack(predictions,dim=1).cpu().numpy()[rows[:,None],value_pos]


@torch.inference_mode()
def per_key(net, ids, closed, entities, skip):
    """Render each report and resolve hidden fields with singleton-key queries."""
    attr=ids[:,5:cap.PREFIX-1:2]
    values=ids[:,6:cap.PREFIX-1:2].copy()
    rows,columns=np.where(closed)
    high,low=cap.entities_as_tokens(entities[rows])
    p=np.column_stack((np.full(len(rows),cap.BOS),np.full(len(rows),cap.DRILL),high,low,attr[rows,columns]))
    values[rows,columns]=np.concatenate([
        net(torch.from_numpy(p[start:start+512]).cuda(),skip,last=True,last_reader_only=True)[:,0].argmax(-1).cpu().numpy()
        for start in range(0,len(p),512)
    ])
    return values


def intervention(net, db, split, skip):
    ids,weights,entities=cap.report_cases(db,EVAL_SEED,split)
    _,gold,closed=schema_fields(ids,weights)
    if not np.array_equal(closed,ids[:,6:cap.PREFIX-1:2]==cap.BLANK):
        raise ValueError("hidden-value mask differs from the visible prompt")
    result={}
    for policy,kwargs in (("syntax",False),("syntax-and-copy",True),("per-key",None)):
        values=per_key(net,ids,closed,entities,skip) if kwargs is None else fixed_schema(net,ids,weights,kwargs,skip)
        correct=values==gold
        result[policy]=dict(closed=int(correct[closed].sum()),closed_total=int(closed.sum()),
                            copy=int(correct[~closed].sum()),copy_total=int((~closed).sum()),
                            all_closed=int((correct|~closed).all(1).sum()),exact=int(correct.all(1).sum()),
                            reports=len(ids))
    return result


def evaluate(net, db, split, skip):
    checkpoint=net.to(dtype=torch.bfloat16).eval()
    scores=dict(single=cap.independent_recall(checkpoint,skip,db,EVAL_SEED,split,torch.device("cuda")),
                report=cap.report_scores(checkpoint,skip,db,EVAL_SEED,split,torch.device("cuda")))
    return scores


def diagnose(checkpoint, arm, skip):
    torch.set_num_threads(1)
    db=cap.fact_table(1000,147)
    net=load(checkpoint,arm).to(dtype=torch.bfloat16).eval()
    data=dict(checkpoint=str(checkpoint),test=evaluate(net,db,"test",skip),
              interventions=intervention(net,db,"test",skip))
    name="anchor" if arm=="full36" else f"anchor-{arm}"
    write_json(OUT/f"{name}.json",data)
    print(json.dumps(data),flush=True)


def audit():
    torch.set_num_threads(1)
    db=cap.fact_table(1000,147)
    cases = [("anchor","full36",BASE/"full36/e0100.safetensors"),
             ("anchor-static26","static26",BASE/"static26/e0100.safetensors")]
    for file in sorted(OUT.glob("*/done.json")):
        result=json.loads(file.read_text())
        arm="static26" if file.parent.name.endswith("-static26") else "full36"
        cases.append((file.parent.name,arm,file.parent/f"step-{result['step']}.safetensors"))
    results={}
    for name,arm,checkpoint in cases:
        net=load(checkpoint,arm).to(dtype=torch.bfloat16).eval()
        skip=cap.SHAPE.middle(36-cap.DEPTHS[arm])
        results[name]=dict(test=evaluate(net,db,"test",skip),interventions=intervention(net,db,"test",skip))
        print(name,results[name],flush=True)
    write_json(OUT/"paired-report-eval.json",results)


def train(a, anchor, skip):
    torch.set_num_threads(1)
    torch.manual_seed(147)
    db=cap.fact_table(1000,147)
    net=load(anchor,a.arm)
    output=OUT/(a.mode if a.arm=="full36" else f"{a.mode}-{a.arm}")
    output.mkdir(exist_ok=True,parents=True)
    curve=output/"curve.jsonl"
    if curve.exists():
        raise FileExistsError(curve)
    params=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.02,fused=True)
    started=time.monotonic()
    counts=np.zeros(3,dtype=np.int64)
    for step in range(1,a.steps+1):
        rng=np.random.default_rng([96331,step])
        entity=rng.integers(len(db),size=a.batch)
        attrs=rng.random((len(entity),cap.ATTRIBUTES)).argsort(1)
        curriculum=int(rng.choice((2,4,6))) if 384<step<=704 else 0
        if step%4==0:
            ids=cap.make_drill(db,entity,attrs)
            select=slice(4,None,2)
            weights=None
            counts[0]+=attrs.size
        else:
            hidden=curriculum if a.mode=="copy-first" and step<=704 else cap.RECALL_POSITIONS
            ids,importance=cap.make_report(db,entity,attrs[:,:cap.REPORT_FIELDS],rng,"train",hidden)
            select=slice(cap.PREFIX-1,None)
            weights=torch.from_numpy(np.where(importance==3,4.,importance)).cuda()
            counts[1]+=len(entity)*hidden
            counts[2]+=len(entity)*(cap.REPORT_FIELDS-hidden)
        batch=torch.from_numpy(ids).cuda()
        select_tensor=torch.arange(batch.size(1)-1,device="cuda")[select]
        labels=batch[:,1:][:,select].contiguous()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=a.lr*min(step/48,1.)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=net(batch[:,:-1],skip,output_positions=select_tensor)
            loss=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction="none")
            loss=loss.mean() if weights is None else (loss.view_as(weights)*weights).sum()/weights.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%256==0 or step==a.steps:
            evaluation=deepcopy(net)
            record=dict(step=step,elapsed=round(time.monotonic()-started,3),loss=loss.item(),
                        drill_targets=int(counts[0]),report_recall_targets=int(counts[1]),
                        report_copy_targets=int(counts[2]),dev=evaluate(evaluation,db,"dev",skip))
            with curve.open("a") as f:
                f.write(json.dumps(record)+"\n")
            print(record,flush=True)
    store_weights(net,output/f"step-{a.steps}.safetensors")
    test=evaluate(net,db,"test",skip)
    record.update(mode=a.mode,arm=a.arm,checkpoint=str(anchor),trainable_parameters=params,batch=a.batch,lr=a.lr,
                  host=os.uname().nodename,device=torch.cuda.get_device_name(),test=test,
                  interventions=intervention(net,db,"test",skip))
    write_json(output/"done.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("diagnose","mixed","copy-first","audit"))
    parser.add_argument("--steps",type=int,default=2048)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--lr",type=float,default=.0005)
    parser.add_argument("--arm",choices=("static26","full36"),default="full36")
    args=parser.parse_args()
    anchor=BASE/args.arm/"e0100.safetensors"
    skip=cap.SHAPE.middle(36-cap.DEPTHS[args.arm])
    if args.mode=="audit":
        audit()
    elif args.mode=="diagnose":
        diagnose(anchor,args.arm,skip)
    else:
        train(args,anchor,skip)
