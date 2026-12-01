"""Score saved weights on identical reports and on the original pretraining formats."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

import check as saved_audit
import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_multiformat import statement
from native_reader_capacity_timing import load_report
from native_reader_pointer import write_json

N=256
TAG="from-e1040-lr0.0003-s24000-keyed-sample-trigger2.5-decay4096"


def copy_data(db, seed):
    rng=np.random.default_rng([615733,seed,1,len(dyn.HELD_OUT)])
    entities=rng.choice(dyn.HELD_OUT,N,replace=False)
    attrs=rng.random((N,cap.ATTRIBUTES)).argsort(-1)[:,:cap.REPORT_FIELDS]
    return cap.make_report(db,entities,attrs,rng,"test",0)


def indexed_counts(pred, data, db):
    c=Counter()
    for i,t,e,a,v,k in saved_audit.copy_cases(data,db):
        y=int(pred[i,t])
        c[saved_audit.classify_value(y,v,k)]+=1
    return dict(c)


@torch.inference_mode()
def forward(net, skipped, inputs, select):
    rows=[]
    for i in range(0,len(inputs),64):
        x=torch.as_tensor(np.ascontiguousarray(inputs[i:i+64]),device="cuda")
        out=net(x,skipped)[:,select].argmax(-1).cpu().numpy()
        rows.append(out)
    return np.concatenate(rows)


def new_roll(net, data, skip):
    return saved_audit.roll(net,data,skipped=len(skip))


def copy_breakdown(audit, data, db):
    ids, _ = data
    other=Counter()
    ordered={}
    by_case=Counter()
    for r in audit["fields"]:
        seq=ids[r["case"]]
        by_case[r["case"]]+=1
        rank=by_case[r["case"]]
        ordered.setdefault(rank,Counter())[r["status"]]+=1
        if r["status"]=="other_value":
            guess=r["emitted"]
            if guess in seq[6:cap.PREFIX-1:2]:
                other["other_supplied_value"]+=1
            if guess in db[r["entity"]]:
                other["other_stored_value_for_entity"]+=1
    audit["ordinal_counts"]={i:dict(m) for i,m in ordered.items()}
    audit["other_value_matches"]=dict(other)
    return audit


def fixed_audit():
    seed=147
    dyn.configure(40000,"multicopy",seed)
    db=cap.fact_table(40000,seed)
    test=dyn.report_cases(db,"test",N,dyn.HELD_OUT)
    pure=copy_data(db,seed)
    assert np.array_equal(test[0][:,2:5],pure[0][:,2:5])
    assert np.array_equal(test[0][:,5:cap.PREFIX-1:2],pure[0][:,5:cap.PREFIX-1:2])
    for j,pos,_,_,value,_ in saved_audit.copy_cases(test,db):
        assert pure[0][j,cap.PREFIX+pos]==value
    result={}
    for label,arm,tail in (("fixed26","fixed26","-graph"),("fixed26_copy12","fixed26","-copy-on-decay12-graph"),
                           ("fixed36","fixed36","-graph")):
        path=dyn.OUT/f"{arm}-{TAG}{tail}"
        net=load_report(path,"static26" if arm=="fixed26" else "full36",seed)
        skip=dyn.skip_of(arm)
        mixed=copy_breakdown(saved_audit.audit_copies(new_roll(net,test,skip),test,db),test,db)
        copyonly=saved_audit.audit_copies(new_roll(net,pure,skip),pure,db)
        indexed=indexed_counts(forward(net,skip,test[0][:,:-1],slice(cap.PREFIX-1,None)),test,db)
        result[label]=dict(run=str(path),mixed=mixed,pure_copy_counts=copyonly["counts"],
                           mixed_gold_prefix_counts=indexed)
        print(label,mixed["counts"],mixed["ordinal_counts"],mixed["other_value_matches"],
              "pure",copyonly["counts"],"gold-prefix",indexed,flush=True)
    write_json(dyn.BASE/"report-diagnostics"/"fixed-copy-value-audit-4090.json",
               dict(device=torch.cuda.get_device_name(),runs=result))


def format_accuracy(pred, truth):
    return dict(correct=int((pred==truth).sum()),count=int(truth.size))


def mother_audit(selections, output_seed, exposure=1040):
    result=[]
    for seed,recipe,arm in selections:
        dyn.configure(40000,"multicopy",seed)
        r=np.random.default_rng([22673,seed])
        db=cap.fact_table(40000,seed)
        entity=r.choice(dyn.HELD_OUT,N,replace=False)
        attrs=r.random((N,cap.ATTRIBUTES)).argsort(-1)
        parent=dyn.BASE/f"ffn1-{recipe}-fmt-multicopy"/arm/f"e{exposure:04d}.safetensors"
        net=narrow_factory(1.)(arm,seed)
        net.load_state_dict(load_file(str(parent)))
        net=net.to(device="cuda",dtype=torch.bfloat16).eval()
        skip=cap.SHAPE.middle(10) if arm=="static26" else ()
        drill=cap.make_drill(db,entity,attrs)
        query=np.column_stack((drill[:,:4],drill[:,4::2]))
        truth=drill[:,5::2]
        stmt,t,select,sw=statement(db,entity,attrs,r)
        pure=copy_data(db,seed)
        p=forward(net,skip,pure[0][:,:-1],slice(cap.PREFIX-1,None))
        pm=pure[1]==3
        saved=parent.parent/f"done-e{exposure:04d}.json"
        norm = (json.loads(saved.read_text())["test"]["single"] if saved.is_file()
                else cap.independent_recall(net, skip, db, seed, "test", torch.device("cuda")))
        scores={
            "single_query":dict(correct=norm["correct"],count=norm["count"]),
            "queries_packed":format_accuracy(forward(net,skip,query,slice(4,None)),truth),
            "autoregressive":format_accuracy(forward(net,skip,drill[:,:-1],slice(4,None,2)),truth),
            "statement":format_accuracy(forward(net,skip,stmt,select)[sw==1],t[sw==1]),
            "copy_only_teacher":format_accuracy(p[pm],pure[0][:,cap.PREFIX:][pm]),
        }
        actual=new_roll(net,pure,skip)
        copied=saved_audit.audit_copies(actual,pure,db)["counts"]
        scores["copy_only_free"]=dict(correct=copied.get("prompt_correct",0),count=int(pm.sum()),
                                      exact=saved_audit.stats(actual,pure)["exact"],report_count=N)
        result.append(dict(seed=seed,recipe=recipe,arm=arm,source=str(parent),scores=scores))
        print(seed,recipe,arm,{k:(v["correct"],v["count"],v.get("exact")) for k,v in scores.items()},flush=True)
    out=cap.ROOT/f"d192-n40000-s{output_seed}"/"report-diagnostics"/f"e{exposure:04d}-format-audit-4090.json"
    write_json(out,dict(device=torch.cuda.get_device_name(),audits=result))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "fixed":
        fixed_audit()
    else:
        seed = int(sys.argv[2])
        mother_audit(((seed, "split", "static26"), (seed, "split", "full36")), seed)
