"""Continue one registered native Reader arm with matched global batches across DDP sizes."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file,save_file
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from native_reader_data import RUN as BASE
from native_reader_dense_data import RUN, dump
from native_reader_model import Shape,ReaderLM


def hash_file(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def store_weights(net,out):
    tmp=out.with_suffix(".tmp")
    save_file({k:v.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for k,v in net.state_dict().items()},str(tmp))
    tmp.replace(out)


def train(a):
    rank=int(os.environ["RANK"])
    world=int(os.environ["WORLD_SIZE"])
    local=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev=torch.device("cuda",local)
    dist.init_process_group("nccl",timeout=timedelta(minutes=12))
    phase=a.phase_dir or RUN
    cfg=json.loads((phase/"data.json").read_text())
    extension="family_loss_shares" in cfg
    assert extension == bool(a.parent_step)
    parent=a.parent_step or 0
    seed=cfg["starting_seed"]
    pilot=BASE/f"{a.arm}-{seed}"
    trial=phase/a.arm
    artifacts=trial if cfg.get("separate_weights") else RUN/a.arm
    data_dir=RUN/cfg["shard_source"] if "shard_source" in cfg else phase
    trial.mkdir(exist_ok=True)
    if (trial/"done.json").exists(): raise FileExistsError(trial/"done.json")
    torch.manual_seed(seed)
    net=ReaderLM(Shape(),a.arm!="dense")
    if extension:
        initial=RUN/cfg["initial_weights"] if "initial_weights" in cfg else RUN/a.arm/f"step-{parent}.safetensors"
    else:
        initial=pilot/"weights.safetensors"
        assert hash_file(initial)==json.loads((pilot/"training.json").read_text())["weights_sha256"]
    net.load_state_dict(load_file(str(initial)))
    if cfg.get("middle_only"):
        if cfg.get("promote_short_probability") != 1.0:
            raise ValueError("middle-only training needs an active middle path on every update")
        net.requires_grad_(False)
        for index in net.s.middle(15):
            net.blocks[index].requires_grad_(True)
        # This norm also feeds the global KV projection on the 21-layer shortcut.
        net.blocks[net.s.split].attn_norm.requires_grad_(False)
    net.to(dev)
    ddp=DDP(net,device_ids=[local],broadcast_buffers=False,find_unused_parameters=a.arm=="elastic",gradient_as_bucket_view=True,bucket_cap_mb=64)
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
    ddp.register_comm_hook(state=None,hook=bf16_compress_hook)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=0.00045,betas=(.9,.95),weight_decay=.08,fused=True)
    cfg_hash=hash_file(phase/"data.json")
    start,wall=0,0.
    state=trial/"resume.pt"
    if state.exists():
        old=torch.load(state,map_location="cpu",weights_only=True)
        assert old["config"]==cfg_hash and old["arm"]==a.arm
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        start,wall=old["step"],old["wall"]
        del old
    batch,seq,total=cfg["batch"],cfg["seq"],cfg["steps"]
    assert batch%(world*a.micro)==0
    per_rank=batch//world
    milestones=(640,1280,total) if extension else (128,512,1536,3072,total)
    shard=-1
    history=trial/"log.jsonl"
    dist.barrier()
    tick=time.perf_counter()
    for step in range(start,total):
        offset=(step*batch)%cfg["shard_rows"]
        file=(step*batch)//cfg["shard_rows"]
        if file!=shard:
            with np.load(data_dir/f"shard-{file+cfg.get('first_shard',0):03}.npz") as data:
                all_ids=data["ids"]
                all_flags=data["tags"] if extension else np.unpackbits(data["flags"],axis=1,bitorder="little",count=seq+1)
            shard=file
        marks=all_flags[offset:offset+batch,1:]
        if extension:
            families=marks & 7
            multiplier=1+(marks >> 3)
            totals=np.bincount(families.ravel(),weights=multiplier.ravel(),minlength=6)
            assert (totals[1:]>0).all()
            weights=np.array(cfg["family_loss_shares"])/np.maximum(totals,1)
            target_weights=(weights[families]*multiplier).astype(np.float32)
            lm_share=.15
        else:
            count_ans=marks.sum().item()
            target_weights=marks
            lm_share=.25
        sl=slice(offset+rank*per_rank,offset+(rank+1)*per_rank)
        # Upload once per rank, preserving target weights and order across different DDP sizes.
        xs=torch.as_tensor(all_ids[sl].astype(np.int32),device=dev).long()
        flags=torch.as_tensor(target_weights[rank*per_rank:(rank+1)*per_rank],device=dev,dtype=torch.float32)
        schedule=random.Random(67381+parent+step)
        k=schedule.choice(cfg["skip_choices"]) if a.arm=="elastic" else 0
        skip=net.s.middle(k,schedule.randrange(16-k)) if k else ()
        if k and random.Random(964931+step).random()<cfg.get("promote_short_probability",0.):
            k,skip=0,()
        progress=step/(total-1)
        warm=min(1.,(step+1)/(64 if extension else 128))
        decay=max(0.,min(1.,(progress-.85)/.15))
        opt.param_groups[0]["lr"]=(.00020 if extension else .00045)*warm*(.55+.45*math.cos(math.pi*decay))
        opt.zero_grad(set_to_none=True)
        local_loss=torch.zeros((),device=dev)
        for m in range(0,per_rank,a.micro):
            chunk=xs[m:m+a.micro]
            sync=nullcontext() if m+a.micro==per_rank else ddp.no_sync()
            with sync:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    y=ddp(chunk[:,:-1],skip)
                    ce=F.cross_entropy(y.flatten(0,1),chunk[:,1:].reshape(-1),reduction="none")
                    answer_loss=(ce*flags[m:m+a.micro].reshape(-1)).sum()
                    if extension:
                        loss=lm_share*ce.sum()*(world/(batch*seq))+world*answer_loss
                    else:
                        loss=.25*ce.sum()*(world/(batch*seq))+.75*answer_loss*(world/count_ans)
                loss.backward()
                local_loss+=loss.detach()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==start or (step+1)%16==0:
            dist.all_reduce(local_loss)
            value=local_loss.item()/world
            if rank==0:
                secs=wall+time.perf_counter()-tick
                msg={"step":step+1,"tokens":(step+1)*batch*seq,"loss":value,"seconds":secs,
                     "tokens_per_second":(step+1)*batch*seq/secs,"k":k,"lr":opt.param_groups[0]["lr"]}
                with history.open("a") as f:print(json.dumps(msg),file=f)
                print(msg,flush=True)
        if (step+1) in milestones or (step+1)%512==0:
            if rank==0:
                completed=step+1
                if completed in milestones:
                    store_weights(net,artifacts/f"step-{parent+completed}.safetensors")
                if completed<total:
                    temp=state.with_suffix(".tmp")
                    torch.save({"model":net.state_dict(),"opt":opt.state_dict(),"step":completed,"arm":a.arm,
                                "config":cfg_hash,"wall":wall+time.perf_counter()-tick},temp)
                    temp.replace(state)
                else:
                    dump(trial/"done.json",{"tokens_new":total*batch*seq,"steps":total,"parent_step":parent,"device":torch.cuda.get_device_name(),
                         "torch":str(torch.__version__),"world":world,"micro":a.micro,"data_sha256":cfg_hash,
                         "seconds":wall+time.perf_counter()-tick,"weights_sha256":hash_file(artifacts/f"step-{parent+total}.safetensors")})
            dist.barrier()
        if extension and (step+1)%64==0 and step+1<total:
            cutoff=torch.tensor([0],device=dev,dtype=torch.int32)
            decision=phase/"selected.json"
            if rank==0 and decision.exists():
                selected=json.loads(decision.read_text())["step"]
                cutoff.fill_(int(parent+step+1>=selected))
            dist.broadcast(cutoff,src=0)
            if cutoff.item():
                if rank==0:
                    dump(trial/"stopped.json",{"trained_steps":step+1,"selected_checkpoint":selected,
                         "seconds":wall+time.perf_counter()-tick})
                break
    dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=["dense","shared","elastic"])
    p.add_argument("--micro",type=int,default=4)
    p.add_argument("--phase-dir",type=Path)
    p.add_argument("--parent-step",type=int)
    train(p.parse_args())
