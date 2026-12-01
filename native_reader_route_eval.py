"""Paired free generation and real B1 timings for shared-Reader task studies."""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

import native_reader_closed_book as book
import native_reader_reasoning_length as reasoning
from native_reader_pointer import model, write_json
from native_reader_selector import Probe


@dataclass
class Problems:
    prompt: np.ndarray
    answer: np.ndarray
    roles: np.ndarray

    @property
    def limit(self):
        return self.answer.shape[1]+6

    def take(self, ids):
        return Problems(self.prompt[ids],self.answer[ids],self.roles[ids])


def cases(task, entities, seed, split, count, fmt, fields, layout, test_series=0):
    if task=="book":
        stream = {"probe": 57318, "cal": 65381, "test": 78911}
        rng=np.random.default_rng([314159,entities,seed,stream[split]+(test_series if split=="test" else 0)])
        ids,_,roles,_=book.batch(book.table(entities,seed),rng,count,split,fields=fields)
        start=6+2*fields
        return Problems(ids[:,:start],ids[:,start:],roles[:,start-1:])
    sample_index = 5 + (test_series if split=="test" else 0)
    prefix,answer,roles,_=reasoning.batch(seed,sample_index,count,split,fmt=="scratch",layout=layout)
    return Problems(prefix,answer,roles)


def role_schedule(task, problems, layout="positional"):
    prompt = problems.prompt
    deep = np.zeros((len(prompt),problems.limit),dtype=bool)
    if task=="book":
        for field,(attr,supplied) in enumerate(zip(prompt[:,5:-1:2].T,prompt[:,6:-1:2].T)):
            at = 4*field + 1 + ((attr-book.ATTR+prompt[:,4]-book.STYLE)%2)
            deep[np.arange(len(prompt)),at] = supplied==book.BLANK
    else:
        columns = prompt[:,4:-1:5] if layout=="arithmetic" else prompt[:,-12:-1:2]
        commands = columns-reasoning.OP
        for field,command in enumerate(commands.T):
            deep[:,6*field+4] = reasoning.OPERATIONS[command,1]>1
    if not np.array_equal(deep[:,:problems.answer.shape[1]],problems.roles==2):
        raise ValueError("Calculation schedule differs from prompt-derived positions")
    return ~deep


@torch.inference_mode()
def generate(net, prompt, limit, *, skipped=0, probe=None, threshold=None, short_plan=None, phases=None):
    ids = torch.as_tensor(prompt,device="cuda")
    batch, prefix_len = ids.shape
    if phases is not None:
        if batch != 1:
            raise ValueError("Phase timings require batch size 1")
        phases.update(prefill_ms=0., decode_ms=0., selector_ms=0.)
    cache = net.allocate(batch,prefix_len+limit)
    short = net.s.middle(15)
    skip = net.s.middle(skipped)
    ended = torch.zeros(batch,device="cuda",dtype=torch.bool)
    next_tokens, decisions = [], []
    if short_plan is not None and batch>1:
        short_plan = torch.as_tensor(short_plan,device="cuda")
    for step in range(limit):
        selector_ms = 0.
        if phases is not None:
            step_start = time.perf_counter()
        if probe is not None or short_plan is not None:
            def router(feature):
                nonlocal selector_ms
                measure = phases is not None and probe is not None
                if measure:
                    torch.cuda.synchronize()
                    selector_start = time.perf_counter()
                small = (probe(feature.float())[:,0]<=threshold if probe is not None
                         else short_plan[:,step])
                if batch==1:
                    take_short = bool(small[0])
                    if measure:
                        selector_ms = (time.perf_counter() - selector_start) * 1000.
                    decisions.append(take_short)
                    return short if take_short else ()
                decisions.append(small)
                return ~small
        else:
            router = None
        pos = 0 if step==0 else prefix_len+step-1
        new = net(ids,skip,cache,pos,True,router=router,last_reader_only=True)[:,0].argmax(-1)
        next_tokens.append(new)
        ids = new[:,None]
        ended |= new==1
        done = bool(ended.all())
        if phases is not None:
            phase = "prefill_ms" if step == 0 else "decode_ms"
            phases[phase] += (time.perf_counter() - step_start) * 1000. - selector_ms
            phases["selector_ms"] += selector_ms
        if done:
            break
    output = torch.stack(next_tokens,dim=1).cpu().numpy()
    if probe is None and short_plan is None:
        routes = np.full(output.shape,skipped==15,dtype=bool)
    elif batch==1:
        routes = np.array([decisions],dtype=bool)
    else:
        routes = torch.stack(decisions,dim=1).cpu().numpy()
    return output,routes


def tail_until_eos(tokens):
    pos = np.flatnonzero(tokens==1)
    return tokens[:pos[0]+1] if pos.size else tokens


def score(task, tokens, routes, problems):
    records = []
    for i,(out,short) in enumerate(zip(tokens,routes)):
        out = tail_until_eos(out)
        suffix = problems.answer[i]
        gold = suffix[suffix>=0]
        roles = problems.roles[i,:len(gold)]
        primary = []
        copied = []
        if task=="book":
            field_ids = problems.prompt[i,5:-1:2]
            for field,attr in enumerate(field_ids):
                wanted = gold[4*field:4*field+4]
                desired = wanted[(wanted>=book.VALUE)&(wanted<book.VALUE+1024)][0]
                loc = np.flatnonzero(out==attr)
                good = False
                if len(loc)==1:
                    remaining = out[loc[0]+1:]
                    end = np.flatnonzero((remaining==book.STOP)|(remaining==book.EOS)|
                                         ((remaining>=book.ATTR)&(remaining<book.ATTR+8)))
                    field_output=remaining[:end[0]] if end.size else remaining
                    values=field_output[(field_output>=book.VALUE)&(field_output<book.VALUE+1024)]
                    good = len(values)==1 and values[0]==desired
                target = primary if 2 in roles[4*field:4*field+4] else copied
                target.append(bool(good))
        else:
            hard=[]
            for field,at in enumerate(np.flatnonzero((roles==1)|(roles==2))):
                loc=np.flatnonzero(out==reasoning.ROW+field)
                good=False
                if len(loc)==1:
                    remaining=out[loc[0]+1:]
                    boundary=np.flatnonzero((remaining==reasoning.STOP)|(remaining==reasoning.EOS)|
                                             ((remaining>=reasoning.ROW)&(remaining<reasoning.ROW+6)))
                    block=remaining[:boundary[0]] if boundary.size else remaining
                    marker=np.flatnonzero(block==reasoning.RESULT)
                    if len(marker)==1 and marker[0]+1<len(block):
                        good=block[marker[0]+1]==gold[at]
                primary.append(bool(good))
                hard.append(roles[at]==2)
        recorded_roles=np.pad(roles,(0,max(0,len(out)-len(roles))))[:len(out)]
        record=dict(id=i,values=primary,copied=copied,all_values=all(primary),
                    exact=bool(np.array_equal(out,gold)),eos=bool(len(out) and out[-1]==1),tokens=out.tolist(),
                    short=short[:len(out)].tolist(),jobs=list(map(int,recorded_roles)))
        if task=="reasoning":
            record["hard"]=list(map(bool,hard))
        records.append(record)
    return records


def roll(task, net, problems, **kw):
    all_rows=[]
    for lo in range(0,len(problems.prompt),32):
        sl=slice(lo,lo+32)
        group=problems.take(sl)
        args=dict(kw)
        if "short_plan" in args:
            args["short_plan"] = args["short_plan"][sl]
        out,routes=generate(net,group.prompt,problems.limit,**args)
        rows=score(task,out,routes,group)
        for row in rows:
            row["id"]+=lo
        all_rows.extend(rows)
    return all_rows


@torch.inference_mode()
def probe_data(net, problems):
    output, labels=[],[]
    pos=problems.prompt.shape[1]-1
    capture=[]
    def capture_norm(module,args,value):
        capture.append(value)
    handle=net.blocks[net.s.split].attn_norm.register_forward_hook(capture_norm)
    try:
        for lo in range(0,len(problems.prompt),24):
            sub=problems.take(slice(lo,lo+24))
            ids=torch.as_tensor(np.column_stack((sub.prompt,np.maximum(sub.answer,0)))[:,:-1],device="cuda")
            keep=torch.as_tensor(sub.answer>=0,device="cuda")
            full=net(ids)[:,pos:][keep].float().log_softmax(-1)
            feature=capture.pop()[:,pos:][keep]
            short=net(ids,net.s.middle(15))[:,pos:][keep].float().log_softmax(-1)
            capture.clear()
            kl=(short.exp()*(short-full)).sum(-1).clamp_min(0)
            output.append(feature.float().cpu().numpy())
            labels.append((kl+1e-6).log().cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(output),np.concatenate(labels)


def train_probe(net, train, cal):
    embeddings,y=probe_data(net,train)
    x=torch.from_numpy(embeddings).cuda()
    targets=torch.from_numpy(y).cuda()
    targets=(targets-targets.mean())/targets.std().clamp_min(.01)
    torch.manual_seed(52710)
    probe=Probe(net.s.width).cuda()
    opt=torch.optim.AdamW(probe.parameters(),lr=.001)
    for _ in range(14):
        for ix in torch.randperm(len(x),device="cuda").split(512):
            loss=F.smooth_l1_loss(probe(x[ix])[:,0],targets[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    probe.eval()
    features,_=probe_data(net,cal)
    with torch.inference_mode():
        scores=probe(torch.from_numpy(features).cuda())[:,0].cpu().numpy()
    return probe, scores


def summary(rows):
    short=np.array([x for row in rows for x in row["short"]],dtype=bool)
    roles=np.array([x for row in rows for x in row["jobs"]])
    hard=[v for r in rows if "hard" in r for v,h in zip(r["values"],r["hard"]) if h]
    return dict(count=len(rows),values=sum(sum(v["values"]) for v in rows),value_total=sum(len(v["values"]) for v in rows),
                hard=sum(hard),hard_total=len(hard),copy=sum(sum(v["copied"]) for v in rows),
                copy_total=sum(len(v["copied"]) for v in rows),all_values=sum(v["all_values"] for v in rows),
                exact=sum(v["exact"] for v in rows),eos=sum(v["eos"] for v in rows),
                mean_tokens=float(np.mean([len(v["tokens"]) for v in rows])),short=float(short.mean()),
                short_by_role={str(r):float(short[roles==r].mean()) for r in np.unique(roles)})


def random_plan(rows, cap, seed):
    rng=np.random.default_rng(seed)
    choices=np.ones((len(rows),cap),dtype=bool)
    opportunities=np.zeros_like(choices)
    for i,row in enumerate(rows):
        count=len(row["short"])
        choices[i,:count]=row["short"]
        opportunities[i,:count]=True
    for step in range(cap):
        mask=opportunities[:,step]
        valid=choices[mask,step]
        if valid.size:
            choices[mask,step]=rng.permutation(valid)
            choices[~mask,step]=rng.random((~mask).sum())<valid.mean()
    return choices


def timing(task, nets, decisions, tests, paths, count, repeats):
    rng=np.random.default_rng(49631)
    ids=rng.choice(len(next(iter(tests.values())).prompt),count,replace=False)
    elapsed=[]
    for name in paths:
        arm,fmt,kw=decisions[name]
        args={k:v[:1] if k=="short_plan" else v for k,v in kw.items()}
        generate(nets[arm],tests[fmt].prompt[:1],tests[fmt].limit,**args)
    for rep in range(repeats):
        for ix in rng.permutation(ids):
            for name in rng.permutation(paths):
                arm,fmt,kw=decisions[name]
                args={k:v[ix:ix+1] if k=="short_plan" else v for k,v in kw.items()}
                case=tests[fmt].take(slice(ix,ix+1))
                torch.cuda.synchronize()
                start=time.perf_counter()
                tokens,routes=generate(nets[arm],case.prompt,case.limit,**args)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                row=score(task,tokens,routes,case)[0]
                elapsed.append(dict(id=int(ix),repeat=rep,name=str(name),ms=ms,values=row["values"],
                                    exact=row["exact"],tokens=len(row["tokens"]),short=sum(row["short"])))
    return elapsed


def run(a):
    torch.set_num_threads(1)
    n,seed,step = a.entities,a.seed,a.step
    root = book.ROOT/f"n{n}-s{seed}" if a.task=="book" else reasoning.run_root(seed,a.layout)
    out = root/f"free-{step}-{a.site}" if a.task=="reasoning" else root/f"free-{step}-{a.fields}fields-{a.site}"
    out.mkdir(parents=True,exist_ok=True)
    nets={arm:model(arm,root/arm/f"step-{step}.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
          for arm in book.SKIP}
    def sample(split,count,fmt):
        return cases(a.task,n,seed,split,count,fmt,a.fields,a.layout,a.test_series)
    base = "report" if a.task=="book" else "compact"
    train=sample("probe",896,base)
    cal=sample("cal",192,base)
    tests={fmt:sample("test",a.count,fmt) for fmt in (base,"scratch") if fmt!="scratch" or a.task=="reasoning"}
    probe, scores=train_probe(nets["elastic"],train,cal)
    trials=[]
    for rate in (.70,.75,.80,.85,.90,.95):
        cut=float(np.quantile(scores,rate))
        measurements=summary(roll(a.task,nets["elastic"],cal,probe=probe,threshold=cut))
        trials.append(dict(target=rate,cut=cut,**measurements))
    usable=[row for row in trials if row["short"]>=.70] or trials[-1:]
    locked=max(usable,key=lambda row:(row["all_values"],row["values"],row["short"]))
    save_file({k:v.detach().cpu().contiguous() for k,v in probe.state_dict().items()},str(out/"probe.safetensors"))
    write_json(out/"probe.json",{"target":"log(KL(short || full)+1e-6)", "cal":trials,"locked":locked,
                                 "fit_reports":len(train.prompt),"parameters":sum(p.numel() for p in probe.parameters())})
    print("threshold locked",locked,flush=True)
    paths = {}
    for fmt in tests:
        for arm in ("static21","static26","full36"):
            paths[f"{arm}/{fmt}"]=(arm,fmt,{"skipped":book.SKIP[arm]})
        for skip in (0,15):
            paths[f"elastic{36-skip}/{fmt}"]=("elastic",fmt,{"skipped":skip})
    paths["selector"]=("elastic",base,{"probe":probe,"threshold":locked["cut"]})
    paths["prompt-rule"]=("elastic",base,{"short_plan":role_schedule(a.task,tests[base],a.layout)})
    predictions={}
    for name,(arm,fmt,kw) in paths.items():
        predictions[name]=roll(a.task,nets[arm],tests[fmt],**kw)
        print(name,summary(predictions[name]),flush=True)
    rng_seeds=[14983+41*i for i in range(4)]
    for i,rand in enumerate(rng_seeds):
        plan=random_plan(predictions["selector"],tests[base].limit,rand)
        predictions[f"random-{i}"]=roll(a.task,nets["elastic"],tests[base],short_plan=plan)
    totals={n:summary(rows) for n,rows in predictions.items()}
    write_json(out/"predictions.json",predictions)
    write_json(out/"quality.json",totals)
    if a.timing_cases:
        time_paths=[f"{arm}/{fmt}" for fmt in tests for arm in ("static21","static26")]
        time_paths += [f"full36/{base}",f"elastic36/{base}","selector","prompt-rule"]
        if a.task=="reasoning":
            time_paths.extend(["full36/scratch","elastic21/scratch"])
        times=timing(a.task,nets,paths,tests,time_paths,a.timing_cases,2)
        write_json(out/"timing.json",dict(device=torch.cuda.get_device_name(),seed=seed,records=times))
    write_json(out/"done.json",dict(device=torch.cuda.get_device_name(),seed=seed,quality=totals,test_series=a.test_series))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("book","reasoning"))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--entities",type=int,default=4096)
    p.add_argument("--fields",type=int,choices=(4,8),default=8)
    p.add_argument("--count",type=int,default=384)
    p.add_argument("--timing-cases",type=int,default=12)
    p.add_argument("--site",required=True)
    p.add_argument("--layout",choices=("positional","keyed","arithmetic"),default="positional")
    p.add_argument("--test-series",type=int,default=0)
    run(p.parse_args())
