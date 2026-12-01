"""Fit a pre-Reader KL probe and calibrate its singleton routing threshold."""
import json
import random

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn

from native_reader_data import BOS, EOS, RUN as BASE, task_row
from native_reader_dense_data import RUN as HD, dump
from native_reader_model import ReaderLM, Shape
from native_reader_oracle import buckets

ROOT = HD / "selector"
TASKS = ("arithmetic", "tracking", "passkey-16", "passkey-128", "passkey-512")
ARMS = ("usual", "two-thirds", "full-only")
RATES = {"fit": 2048, "cal": 256, "test": 256}
SEEDS = {"fit": 347821, "cal": 437819, "test": 715763}


def read(path):
    return json.loads(path.read_text())


def items(split, task):
    return read(ROOT / f"{split}-{task}.json")


def path_for(arm):
    if arm in ("initial", "shared"):
        return HD / ("elastic" if arm=="initial" else "shared") / "step-5760.safetensors"
    step=7680 if arm in ("middle-continued","middle-tracking") else 7040
    return ROOT / arm / "elastic" / f"step-{step}.safetensors"


def model(arm):
    net = ReaderLM(Shape(), True).to(device="cuda", dtype=torch.bfloat16).eval()
    net.load_state_dict(load_file(str(path_for(arm))))
    return net


def register():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "design.json").exists():
        raise FileExistsError("selector design already registered")
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    old = [read(BASE/"eval.json")["tasks"], read(HD/"oracle-design.json")["fresh"],
           read(HD/"oracle-replication-design.json")["fresh"]]
    for i, task in enumerate(TASKS):
        seen = {row["prompt"] for group in old for row in group[task]}
        family, _, length = task.partition("-")
        for split, count in RATES.items():
            rng = random.Random(SEEDS[split] + 137*i)
            rows = []
            while len(rows)<count:
                prompt, answer = task_row(rng, family, split!="fit", int(length or 0))
                if prompt in seen:
                    continue
                seen.add(prompt)
                rows.append({"prompt":prompt, "answer":answer, "ids":[BOS]+tok.encode(prompt).ids})
            dump(ROOT/f"{split}-{task}.json", rows)
    dump(ROOT/"design.json", {"sizes_per_task":RATES,"seeds":SEEDS,"tasks":TASKS,"base_step":5760,
         "target_short_fraction":.70,"candidate_skip":15,"cap":8,"confirmation":"same disjoint 256 fresh prompts/task for all cases, B1, greedy, per model paired; no ranking during serving",
         "probe":"Writer normalized width -> 64 SiLU -> predicted log KL(short || full). Train on frozen short-greedy histories with both logits; affine scalar threshold fit only on calibration.",
         "comparison":"full, static skip15, learned threshold, random at .70 and task/slot-matched random from calibration",
         "structural":"3 equal 1280-update continuations on shards 20:60, common early weights, same minibatches. Promote half/all short draws to full. Primary endpoints full+skip15 paired dev and fresh, 90/96 tracking target. Higher full rate costs more training FLOPs.",
         "selection":"follow up initial online selector and one structural model: choose largest positive tracking gap full minus short among partial schedules with >=90/96 full tracking and >=82/96 full math and each retrieval on old dev; otherwise best eligible full tracking, ties prefer two-thirds. Full-only is a diagnostic control.",
         "timing":"actual 768 trained checkpoint B1 free generation, same full Writer prompt prefill and final-position Readers for all paths, paired shuffled repeats. 4096/5120 width synthetic BF16 lag separately, exact schedule replay. Includes scalar sync and real branch.",
         "precision":"FP32 probe on normalized BF16 Writer output; no task, position or later logits at deployment"})


def register_confirmation():
    tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    previous=[read(BASE/"eval.json")["tasks"],read(HD/"oracle-design.json")["fresh"],
              read(HD/"oracle-replication-design.json")["fresh"]]
    for i,task in enumerate(TASKS):
        path=ROOT/f"confirm-{task}.json"
        if path.exists():
            raise FileExistsError(path)
        seen={r["prompt"] for group in previous for r in group[task]}
        for split in RATES:
            seen.update(r["prompt"] for r in items(split,task))
        family,_,length=task.partition("-")
        rng=random.Random(7168119+137*i)
        rows=[]
        while len(rows)<256:
            prompt,answer=task_row(rng,family,True,int(length or 0))
            if prompt not in seen:
                seen.add(prompt)
                rows.append({"prompt":prompt,"answer":answer,"ids":[BOS]+tok.encode(prompt).ids})
        dump(path,rows)
    (ROOT/"confirmation").mkdir(exist_ok=True)


class Probe(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width,64), nn.SiLU(), nn.Linear(64,1))


def load_probe(arm):
    probe=Probe(768).cuda().eval()
    probe.load_state_dict(load_file(str(ROOT/f"probe-{arm}.safetensors")))
    return probe,read(ROOT/f"probe-{arm}.json")["threshold"]


class OnlineRoute:
    def __init__(self, probe, threshold, shape):
        self.probe, self.threshold = probe,threshold
        self.short = shape.middle(15)
        self.decisions = []

    def __call__(self, feature):
        score=self.probe(feature.float())
        decision=score.item()<=self.threshold
        self.decisions.append(decision)
        return self.short if decision else ()


@torch.inference_mode()
def collect(arm, task):
    net=model(arm)
    short=net.s.middle(15)
    for split in ("fit","cal"):
        rows=items(split,task)
        xs,ys,flips,coords=[],[],[],[]
        for length, ix in buckets(rows):
            ids=torch.tensor([rows[i]["ids"] for i in ix],device="cuda")
            cache=net.allocate(len(ix),length+8)
            alive=torch.ones(len(ix),device="cuda",dtype=torch.bool)
            for t in range(8):
                feature=[]
                def capture(x):
                    feature.append(x)
                    return short
                pos=0 if t==0 else length+t-1
                full=net(ids,cache=cache,pos=pos,last=True,last_reader_only=True)[:,-1].float().log_softmax(-1)
                fast=net(ids,cache=cache,pos=pos,last=True,router=capture,last_reader_only=True)[:,-1].float().log_softmax(-1)
                kl=(fast.exp()*(fast-full)).sum(-1).clamp_min(0)
                nextid=fast.argmax(-1)
                keep=alive.cpu().numpy()
                xs.append(feature[0][alive].half().cpu().numpy())
                ys.append(kl[alive].cpu().numpy())
                flips.append((nextid!=full.argmax(-1))[alive].cpu().numpy())
                coords.extend((i,t) for i,ok in zip(ix,keep) if ok)
                alive=alive & (nextid!=EOS)
                if not alive.any():break
                ids=nextid[:,None]
        np.savez(ROOT/f"features-{arm}-{task}-{split}.npz",x=np.concatenate(xs),kl=np.concatenate(ys),
                 flip=np.concatenate(flips),coord=np.asarray(coords,dtype=np.int32))


def fit(arm):
    torch.manual_seed(86751)
    def dataset(split):
        out=[]
        for task in TASKS:
            with np.load(ROOT/f"features-{arm}-{task}-{split}.npz") as f:
                out.append(tuple(torch.from_numpy(f[k]).cuda() for k in ("x","kl","flip","coord")))
        return out
    train=dataset("fit")
    x=torch.cat([v[0] for v in train]).float()
    kl=torch.cat([v[1] for v in train])
    y=(kl+1e-6).log()
    mean,std=y.mean(),y.std().clamp_min(.01)
    probe=Probe(x.shape[1]).cuda()
    opt=torch.optim.AdamW(probe.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(22):
        for ix in torch.randperm(len(x),device="cuda").split(512):
            pred=probe(x[ix])[:,0]
            loss=nn.functional.smooth_l1_loss(pred,(y[ix]-mean)/std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    probe.eval()
    cal=dataset("cal")
    with torch.no_grad():
        scores=[probe(data[0].float())[:,0].cpu().numpy() for data in cal]
    threshold=float(np.quantile(np.concatenate(scores),.70))
    metrics={}
    for name,score,data in zip(TASKS,scores,cal):
        k=data[1].cpu().numpy(); f=data[2].cpu().numpy(); coord=data[3].cpu().numpy()
        take=score<=threshold
        metrics[name]={"short_fraction":float(take.mean()),"flips":int(f.sum()),"flips_in_short":int(f[take].sum()),
                       "mean_kl_short":float(k[take].mean()) if take.any() else None,
                       "mean_kl_long":float(k[~take].mean()) if (~take).any() else None,
                       "slot_rates":[float(take[coord[:,1]==i].mean()) if (coord[:,1]==i).any() else .7 for i in range(8)]}
    save_file({k:v.cpu().contiguous() for k,v in probe.state_dict().items()},str(ROOT/f"probe-{arm}.safetensors"))
    dump(ROOT/f"probe-{arm}.json",{"arm":arm,"threshold":threshold,"params":sum(v.numel() for v in probe.parameters()),
         "fit_slots":len(x),"cal_slots":sum(map(len,scores)),"target":"standardized log(KL(short||full)+1e-6)",
         "calibration":metrics,"fit_mean":mean.item(),"fit_std":std.item()})
    print(arm,threshold,flush=True)


if __name__=="__main__":
    import sys
    cmd,*args=sys.argv[1:]
    if cmd=="register":register()
    elif cmd=="register-confirm":register_confirmation()
    elif cmd=="collect":collect(*args)
    elif cmd=="fit":fit(*args)
    else:raise ValueError(cmd)
