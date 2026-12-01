"""Measure fixed-depth recall of a large, balanced closed-book fact table."""
import argparse
import copy
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from safetensors.torch import load_file

from native_reader_dense_train import store_weights
from native_reader_model import ReaderLM, Shape
from native_reader_pointer import write_json
from native_reader_route_eval import generate

ROOT = Path("results/native-reader/capacity")
SHAPE = Shape(width=192, heads=12, kv_heads=3)
DEPTHS = {"static21": 21, "static26": 26, "full36": 36}
BOS, EOS, REPORT, DRILL, BLANK, START, IS, STOP = range(8)
ATTR, STYLE, HI, LO, VALUE = 16, 48, 64, 2048, 1024
ATTRIBUTES = 32
VALUES = 1024
PREFIX = 22
RECALL_POSITIONS = 6
REPORT_FIELDS = 8
MILESTONES = (0, 1, 2, 4, 8, 12, 16, 20, 25, 32, 40, 50, 64, 75, 100, 110, 125, 150)


def fact_table(num_entities, seed):
    if not 0 < num_entities <= (VALUE-HI)*(SHAPE.vocab-LO):
        raise ValueError("entity count exceeds the token address space")
    rng = np.random.default_rng([723171, seed])
    return rng.integers(VALUE, VALUE+VALUES, size=(num_entities, ATTRIBUTES), dtype=np.uint16)


def entities_as_tokens(entity):
    return HI+entity//(SHAPE.vocab-LO), LO+entity%(SHAPE.vocab-LO)


def report_partition(attrs):
    packed = np.sum(attrs.astype(np.uint64) << np.arange(0, 5*REPORT_FIELDS, 5, dtype=np.uint64),
                    axis=-1, dtype=np.uint64)
    packed = packed * np.uint64(0x9E3779B97F4A7C15)
    return packed >> np.uint64(62)


def make_report(db, entity, attrs, rng, split, recall_count=RECALL_POSITIONS):
    """Recall the designated attributes and copy the other supplied values."""
    order = rng.random(attrs.shape).argsort(axis=-1)
    ordered = np.take_along_axis(attrs, order, axis=1)
    def allowed(tokens):
        partition = report_partition(tokens)
        if split == "train":
            return partition < 2
        return partition == (2 if split == "dev" else 3)
    bad = ~allowed(ordered)
    while bad.any():
        order[bad] = rng.random((int(bad.sum()), REPORT_FIELDS)).argsort(axis=-1)
        ordered[bad] = np.take_along_axis(attrs[bad], order[bad], axis=1)
        bad = ~allowed(ordered)

    copied = order >= recall_count
    styles = rng.integers(2, size=len(entity))
    known = rng.integers(VALUE, VALUE+VALUES, size=ordered.shape)
    vals = np.where(copied, known, db[entity[:,None], ordered])
    rows = np.arange(len(entity))[:,None]
    ids = np.full((len(entity), PREFIX+4*REPORT_FIELDS+1), BOS, dtype=np.int64)
    ids[:,1] = REPORT
    ids[:,2], ids[:,3] = entities_as_tokens(entity)
    ids[:,4] = STYLE+styles
    ids[:,5:PREFIX-1:2] = ATTR+ordered
    ids[:,6:PREFIX-1:2] = np.where(copied, known, BLANK)
    ids[:,PREFIX-1] = START

    begin = PREFIX+4*np.arange(REPORT_FIELDS)[None,:]
    offset = 1+(ordered+styles[:,None])%2
    positions = begin+offset-PREFIX
    ids[rows,begin] = ATTR+ordered
    ids[rows,begin+offset] = vals
    ids[rows,begin+3-offset] = IS
    ids[rows,begin+3] = STOP
    ids[:,-1] = EOS
    weights = np.ones((len(entity), ids.shape[1]-PREFIX), dtype=np.float32)
    weights[rows,positions] = np.where(copied,3.,6.)
    return ids, weights


def make_drill(db, entity, attrs):
    ids = np.full((len(entity), 4+2*attrs.shape[1]), BOS, dtype=np.int64)
    ids[:,1] = DRILL
    ids[:,2], ids[:,3] = entities_as_tokens(entity)
    ids[:,4::2] = ATTR+attrs
    ids[:,5::2] = db[entity[:,None], attrs]
    return ids


def sweep(db, seed, exposure, batch_size):
    rng = np.random.default_rng([643790, seed, exposure])
    queue = rng.permutation(len(db))
    for batch_index, start in enumerate(range(0,len(queue),batch_size)):
        entity = queue[start:start+batch_size]
        attrs = rng.random((len(entity),ATTRIBUTES)).argsort(axis=-1)
        if batch_index % 4 == 0:
            # Hide six values in the report. Each other true value stays in the
            # drill, even when that attribute displays a supplied distractor.
            ids, weights = make_report(db, entity, attrs[:,:REPORT_FIELDS], rng, "train")
            yield ids, slice(PREFIX-1, None), weights, len(entity)*RECALL_POSITIONS
            attrs = attrs[:,RECALL_POSITIONS:]
        yield make_drill(db,entity,attrs), slice(4,None,2), None, attrs.size


def training_batches(db, seed, exposure, batch_size, packing):
    for ids, selection, weights, facts in sweep(db,seed,exposure,batch_size):
        targets = ids[:,1:][:,selection]
        if packing == "queries" and weights is None:
            # Read the same keys at causal positions, with no true values in
            # the input. Every value has its own loss at the attribute token.
            inputs = np.column_stack((ids[:,:4],ids[:,4::2]))
            selection = slice(4,None)
        else:
            inputs = ids[:,:-1]
        yield inputs,targets,selection,weights,facts


def update_batches(db, seed, exposure, batch_size, packing, updates_per_batch, world):
    for inputs,targets,selection,weights,facts in training_batches(db,seed,exposure,batch_size,packing):
        per_rank = len(inputs)//world
        parts = min(updates_per_batch, per_rank)
        for i in range(parts):
            sl = slice((i*per_rank//parts)*world,((i+1)*per_rank//parts)*world)
            yield (inputs[sl],targets[sl],selection,
                   None if weights is None else weights[sl],facts*(sl.stop-sl.start)//len(inputs))


def backward(net, skip, batch, labels, positions, weights, *, capture=False,
             normalizer=None, clip=True, deep_positions=None, return_token_losses=False):
    with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=not capture):
        options = {"output_positions": positions}
        if deep_positions is not None:
            options["deep_positions"] = deep_positions
        logits=net(batch,skip,**options)
        losses=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction="none")
        if normalizer is not None:
            weighted = losses if weights is None else losses.view_as(weights) * weights
            loss = weighted.sum() * normalizer
        else:
            loss=losses.mean() if weights is None else (losses.view_as(weights)*weights).sum()/weights.sum()
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    if return_token_losses:
        return loss, losses.detach()
    return loss


class CUDABackward:
    """Reuse captured forward/backward kernels while keeping AdamW updates eager."""
    def __init__(self, net, skip, optimizer, *, data_parallel=False, bf16_reduce=False,
                 return_token_losses=False):
        self.net,self.skip,self.optimizer=net,skip,optimizer
        self.return_token_losses = return_token_losses
        self.graphs={}
        self.flat_grad = None
        self.reduce_grad = None
        parameters = tuple(net.parameters())
        if data_parallel:
            sizes = [p.numel() for p in parameters]
            self.flat_grad = parameters[0].new_zeros(sum(sizes))
            if bf16_reduce:
                self.reduce_grad = torch.empty_like(self.flat_grad, dtype=torch.bfloat16)
            for param, view in zip(parameters, self.flat_grad.split(sizes), strict=True):
                param.grad = view.view_as(param)
        else:
            for param in parameters:
                param.grad=torch.zeros_like(param)

    def __call__(self, batch, labels, positions, weights, normalizer=None, *, deep_positions=None):
        args = (batch, labels, positions, weights, deep_positions)
        key = (tuple(None if x is None else (x.shape, x.dtype) for x in args), normalizer)
        if key not in self.graphs:
            options = dict(capture=True, normalizer=normalizer, clip=self.flat_grad is None)
            static=tuple(x.clone() if x is not None else None for x in args)
            if static[4] is not None:
                options["deep_positions"] = static[4]
            if self.return_token_losses:
                options["return_token_losses"] = True
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.optimizer.zero_grad(set_to_none=False)
                backward(self.net,self.skip,*static[:4],**options)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.optimizer.zero_grad(set_to_none=False)
                loss=backward(self.net,self.skip,*static[:4],**options)
            self.graphs[key]=(graph,static,loss)
        graph,static,loss=self.graphs[key]
        for buf,value in zip(static,args):
            if buf is not None:
                buf.copy_(value)
        graph.replay()
        if self.flat_grad is not None:
            # Each rank contributes its sum divided by the global label weight.
            if self.reduce_grad is None:
                dist.all_reduce(self.flat_grad)
            else:
                self.reduce_grad.copy_(self.flat_grad)
                dist.all_reduce(self.reduce_grad)
                self.flat_grad.copy_(self.reduce_grad)
            norm = torch.linalg.vector_norm(self.flat_grad)
            self.flat_grad.mul_((1. / (norm + 1e-6)).clamp(max=1.))
        return loss


def local_batch(rank, world, targets, weights):
    """Partition an optimizer update without dropping samples from uneven shards."""
    start, end = rank * len(targets) // world, (rank + 1) * len(targets) // world
    if start == end:
        return slice(0, 1), 0.
    total = targets.size if weights is None else weights.sum(dtype=np.float64)
    return slice(start, end), 1. / float(total)


def model(arm, seed):
    torch.manual_seed(seed)
    net = ReaderLM(SHAPE, True)
    net.init_weights()
    for i in SHAPE.middle(36-DEPTHS[arm]):
        reader = nn.Module()
        if i == SHAPE.split:
            reader.attn_norm = net.blocks[i].attn_norm
        net.blocks[i] = reader
    return net


@torch.inference_mode()
def independent_recall(net, skip, db, seed, split, device, count=8192):
    rng = np.random.default_rng([86231, seed, 0 if split=="dev" else 1])
    flat = rng.choice(db.size, min(db.size,count), replace=False)
    entity, attr = flat//ATTRIBUTES, flat%ATTRIBUTES
    high, low = entities_as_tokens(entity)
    inputs = np.column_stack((np.full(len(flat),BOS), np.full(len(flat),DRILL), high, low, ATTR+attr))
    values = db[entity,attr].astype(np.int64)
    nll = valid_nll = 0.
    correct = correct_value = 0
    for sl in (slice(i,i+256) for i in range(0,len(flat),256)):
        src = torch.as_tensor(inputs[sl],device=device)
        gold = torch.as_tensor(values[sl],device=device)
        logits = net(src,skip,last=True,last_reader_only=True)[:,0].float()
        relative = logits[:,VALUE:VALUE+VALUES]
        correct += int((logits.argmax(-1)==gold).sum())
        correct_value += int((relative.argmax(-1)+VALUE==gold).sum())
        nll += F.cross_entropy(logits,gold,reduction="sum").item()
        valid_nll += F.cross_entropy(relative,gold-VALUE,reduction="sum").item()
    logloss_bits = valid_nll/len(flat)/np.log(2)
    recovered_bits = (np.log2(VALUES)-logloss_bits)*db.size
    return dict(correct=correct, value_only_correct=correct_value, count=len(flat), nll=nll/len(flat),
                value_nll_bits=float(logloss_bits), recovered_bits=float(recovered_bits),
                recovered_bits_per_parameter=float(recovered_bits/sum(p.numel() for p in net.parameters())))


def report_cases(db, seed, split, count=256):
    rng = np.random.default_rng([615733, seed, 0 if split=="dev" else 1])
    entity = rng.choice(len(db), min(len(db),count), replace=False)
    attrs = rng.random((len(entity),ATTRIBUTES)).argsort(axis=-1)[:,:REPORT_FIELDS]
    ids, weights = make_report(db,entity,attrs,rng,split)
    return ids, weights, entity


@torch.inference_mode()
def report_scores(net, skip, db, seed, split, device, count=256):
    ids, weights, _ = report_cases(db,seed,split,count)
    totals = dict(exact=0, all_recalled=0, recalled=0, copied=0, eos=0, count=len(ids))
    for start in range(0,len(ids),64):
        sl = slice(start,start+64)
        prompt = ids[sl,:PREFIX]
        gold = ids[sl,PREFIX:]
        result,_ = generate(net,prompt,gold.shape[1]+4,skipped=len(skip))
        for row,wanted,importance in zip(result,gold,weights[sl]):
            eos=np.flatnonzero(row==EOS)
            if eos.size:
                row=row[:eos[0]+1]
                totals["eos"] += 1
            totals["exact"] += int(np.array_equal(row,wanted))
            outcomes=[]
            for attr in wanted[::4][:-1]:
                at=np.flatnonzero(row==attr)
                field = np.flatnonzero(wanted==attr)[0]//4
                goal = wanted[4*field:4*field+4]
                target = goal[(goal>=VALUE)&(goal<VALUE+VALUES)][0]
                good=False
                if at.size==1:
                    tail = row[at[0]+1:]
                    boundaries=np.flatnonzero((tail==STOP)|(tail==EOS)|((tail>=ATTR)&(tail<ATTR+ATTRIBUTES)))
                    block = tail[:boundaries[0]] if boundaries.size else tail
                    guesses = block[(block>=VALUE)&(block<VALUE+VALUES)]
                    good = guesses.size==1 and guesses[0]==target
                if (importance[4*field:4*field+4]==6).any():
                    outcomes.append(good)
                else:
                    totals["copied"] += int(good)
            totals["recalled"] += int(sum(outcomes))
            totals["all_recalled"] += int(all(outcomes))
    totals["closed_total"] = len(ids)*RECALL_POSITIONS
    totals["copied_total"] = len(ids)*(REPORT_FIELDS-RECALL_POSITIONS)
    return totals


def evaluate(net, skip, db, seed, split, device, recall_only=False):
    evaluation = copy.deepcopy(net).to(dtype=torch.bfloat16).eval()
    result=dict(single=independent_recall(evaluation,skip,db,seed,split,device))
    if not recall_only:
        result["report"]=report_scores(evaluation,skip,db,seed,split,device)
    return result


def learning_rate(peak, updates, updates_per_batch, exposure, wsd_decay=None):
    lr = peak * min(updates / (96 * updates_per_batch), 1.)
    if wsd_decay is None:
        return lr / (1. + max(0, exposure - 16) / 16) ** .5
    start, end = wsd_decay
    fraction = min(1., max(0., (exposure - start) / (end - start)))
    return lr * (.1 + .9 * (1. + math.cos(math.pi * fraction)) / 2.)


def can_fork_schedule(old, new, exposure):
    old_decay, new_decay = old.get("wsd_decay"), new.get("wsd_decay")
    if old_decay is None or new_decay is None or exposure > min(old_decay[0], new_decay[0]):
        return False
    return {**old, "wsd_decay": new_decay} == new


def train(a):
    torch.set_num_threads(1)
    world = int(os.environ.get("WORLD_SIZE",1))
    rank = int(os.environ.get("RANK",0))
    local = int(os.environ.get("LOCAL_RANK",0))
    torch.cuda.set_device(local)
    device = torch.device("cuda",local)
    graph_dp = a.cuda_graphs and world > 1
    bf16_reduce = getattr(a, "bf16_reduce", False)
    if bf16_reduce and not graph_dp:
        raise ValueError("BF16 reduction requires captured data parallelism")
    if not graph_dp and (a.batch%world or a.entities%world):
        raise ValueError("batch and entity count must divide evenly across devices")
    if a.updates_per_batch<1 or a.weight_decay<0:
        raise ValueError("invalid optimizer configuration")
    if a.cuda_graphs and torch.version.cuda is None and torch.version.hip is None:
        raise ValueError("capture requires CUDA or ROCm")
    if a.cuda_graphs and torch.version.hip is not None:
        torch.backends.cuda.preferred_blas_library("cublas")
    if world>1:
        dist.init_process_group("nccl",timeout=timedelta(minutes=8),device_id=device)
    wsd_decay = getattr(a, "wsd_decay", None)
    resume_from = getattr(a, "resume_from", None)
    if resume_from and a.parent:
        raise ValueError("choose an optimizer checkpoint or a weight-only parent")
    if wsd_decay is not None and not 0 <= wsd_decay[0] < wsd_decay[1]:
        raise ValueError("WSD decay must start before it ends")
    custom_heads = (SHAPE.heads, SHAPE.kv_heads) != (12, 3)

    setting = ROOT/f"d{SHAPE.width}-n{a.entities}-s{a.seed}"
    if a.branch:
        setting = setting/a.branch
    elif (a.packing != "autoregressive" or a.parent or resume_from or a.updates_per_batch!=1
          or a.weight_decay!=.02 or wsd_decay is not None or custom_heads):
        raise ValueError("select a separate branch for a changed training recipe")
    out = setting/a.arm
    out.mkdir(exist_ok=True,parents=True)
    resume = out/"resume.pt"
    cfg = dict(arm=a.arm, seed=a.seed, entities=a.entities, batch=a.batch, lr=a.lr, width=SHAPE.width,
               attributes=ATTRIBUTES, value_alphabet=VALUES, nominal_bits=ATTRIBUTES*a.entities*10)
    if a.branch:
        cfg.update(packing=a.packing,parent=str(a.parent) if a.parent else None)
    if a.updates_per_batch!=1 or a.weight_decay!=.02:
        cfg.update(updates_per_batch=a.updates_per_batch,weight_decay=a.weight_decay)
    if custom_heads or wsd_decay is not None:
        cfg.update(heads=SHAPE.heads, kv_heads=SHAPE.kv_heads)
    if wsd_decay is not None:
        cfg.update(wsd_decay=list(wsd_decay))
    if bf16_reduce:
        cfg.update(bf16_reduce=True)
    start=updates=positions=0
    wall=0.
    net = model(a.arm,a.seed).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=a.weight_decay,fused=True)
    checkpoint = resume if resume.exists() else resume_from
    if checkpoint:
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        fork = checkpoint != resume and can_fork_schedule(saved["config"], cfg, saved["exposure"])
        if saved["config"]!=cfg and not fork:
            raise ValueError("checkpoint configuration mismatch")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start,updates,positions,wall=(saved[key] for key in ("exposure","updates","positions","wall"))
        del saved
    elif a.parent:
        record = json.loads(a.parent.read_text())
        if any(record["config"][field] != cfg[field] for field in ("arm","seed","entities","width")):
            raise ValueError("parent uses a different fact table or model")
        start = record["exposure"]
        net.load_state_dict(load_file(str(a.parent.parent/f"e{start:04d}.safetensors")))
    if start>=a.exposures:
        raise ValueError("this run already reached the requested exposure count")

    ddp = net
    if world>1 and not graph_dp:
        ddp = DistributedDataParallel(net,device_ids=[local],broadcast_buffers=False,
                                      gradient_as_bucket_view=True,bucket_cap_mb=32)
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
        ddp.register_comm_hook(state=None,hook=bf16_compress_hook)
    skip = SHAPE.middle(36-DEPTHS[a.arm])
    captured = CUDABackward(net,skip,opt,data_parallel=graph_dp,bf16_reduce=bf16_reduce) if a.cuda_graphs else None
    db = fact_table(a.entities,a.seed)
    params=sum(p.numel() for p in net.parameters())
    log = out/"curve.jsonl"
    speed = out/"throughput.jsonl"
    report_path = out/f"done-e{a.exposures}.json"
    design = dict(config=cfg,depth=DEPTHS[a.arm],params=params,skip=list(skip),init="from scratch, shared initial tensors",
                  payload_per_entity=320,report_fraction_of_sequences=.20,target_exposures=a.exposures,
                  world=world,host=os.uname().nodename,device=torch.cuda.get_device_name(device),
                  cuda_graphs=a.cuda_graphs,updates_per_batch=a.updates_per_batch,weight_decay=a.weight_decay)
    if a.parent:
        design["init"] = f"continued from {a.parent} with a fresh optimizer"
        design["token_budget_scope"] = "only tokens added by this branch"
    if resume_from:
        design["init"] = f"continued from {resume_from} with its optimizer state"
    if graph_dp:
        dtype = "BF16" if bf16_reduce else "FP32"
        design["gradient_reduction"] = f"global weighted loss, packed {dtype} sum before clipping"
    if rank==0:
        write_json(out/"design.json",design)
        print("starting",design,flush=True)
    tick=time.monotonic()
    train_tick=tick
    train_positions=positions
    for exposure in range(start,a.exposures+1):
        if exposure>start:
            facts = 0
            batches=update_batches(db,a.seed,exposure,a.batch,a.packing,a.updates_per_batch,1 if graph_dp else world)
            for inputs, targets, select, weights, known_facts in batches:
                facts += known_facts
                positions += inputs.size
                if graph_dp:
                    sl, normalizer = local_batch(rank, world, targets, weights)
                else:
                    local_count=len(inputs)//world
                    sl=slice(rank*local_count,(rank+1)*local_count)
                    normalizer=None
                batch = torch.as_tensor(inputs[sl],device=device)
                output_positions = torch.arange(inputs.shape[1],device=device)[select]
                labels = torch.as_tensor(np.ascontiguousarray(targets[sl]),device=device)
                loss_weights=None if weights is None else torch.as_tensor(weights[sl],device=device)
                updates += 1
                lr = learning_rate(a.lr, updates, a.updates_per_batch, exposure, wsd_decay)
                opt.param_groups[0]["lr"] = lr
                if captured is None:
                    opt.zero_grad(set_to_none=True)
                    loss=backward(ddp,skip,batch,labels,output_positions,loss_weights)
                else:
                    loss=captured(batch,labels,output_positions,loss_weights,normalizer)
                opt.step()
                log_step = updates==1 or updates%100==0
                if log_step and graph_dp:
                    loss = loss.detach().clone()
                    dist.all_reduce(loss)
                if rank==0 and log_step:
                    rec=dict(step=updates,working_on_exposure=exposure,loss=loss.item(),input_tokens=positions,lr=lr,
                             train_tps=(positions-train_positions)/max(time.monotonic()-train_tick, .001),
                             wall=wall+time.monotonic()-tick,gpu_memory_gib=torch.cuda.max_memory_allocated(device)/2**30)
                    with speed.open("a") as f:
                        f.write(json.dumps(rec)+"\n")
                    print(rec,flush=True)
            if facts != db.size:
                raise RuntimeError(f"expected {db.size} fact exposures per sweep, got {facts}")

        if exposure in MILESTONES or exposure==a.exposures:
            if rank==0 and (exposure>start or start==0 or (a.parent and not log.exists())):
                rec=dict(exposure=exposure,updates=updates,input_tokens=positions,fact_targets=exposure*db.size,
                         wall=wall+time.monotonic()-tick,dev=evaluate(net,skip,db,a.seed,"dev",device,a.recall_only))
                if exposure==a.exposures:
                    rec["test"]=evaluate(net,skip,db,a.seed,"test",device,a.recall_only)
                with log.open("a") as f:
                    f.write(json.dumps(rec)+"\n")
                print(rec,flush=True)
                if exposure and exposure>start:
                    store_weights(net,out/f"e{exposure:04d}.safetensors")
                    temp=resume.with_suffix(".tmp")
                    torch.save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
                                    exposure=exposure,updates=updates,positions=positions,
                                    wall=wall+time.monotonic()-tick),temp)
                    temp.replace(resume)
                if exposure==a.exposures:
                    write_json(report_path,dict(**design,**rec))
            if world>1:
                dist.barrier()
    if world>1:
        dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=DEPTHS)
    p.add_argument("--seed",type=int,default=147)
    p.add_argument("--entities",type=int,default=50_000)
    p.add_argument("--exposures",type=int,default=25)
    p.add_argument("--batch",type=int,default=250)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--weight-decay",type=float,default=.02)
    p.add_argument("--updates-per-batch",type=int,default=1)
    p.add_argument("--cuda-graphs",action="store_true")
    p.add_argument("--recall-only",action="store_true")
    p.add_argument("--packing",choices=("autoregressive","queries"),default="autoregressive")
    p.add_argument("--branch")
    p.add_argument("--parent",type=Path)
    train(p.parse_args())
