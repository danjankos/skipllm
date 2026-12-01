"""Isolate first-update errors and stopping from later local transitions on the student's own history."""
import argparse
import numpy as np
import torch

from native_reader_pointer import BAR, EOS, FINAL, model, write_json
from native_reader_pointer_curriculum import ROOT
from native_reader_pointer_transfer import ALPHABET, N, generate, problem


def judge(outputs, gold, initial, ops, maps):
    rounds=gold.shape[1]
    counts=np.zeros((rounds,3),dtype=int) # delivered, matches global state, valid from own previous state
    emit_counts=[]
    final_ok=exact=stopped=has_answer=0
    for i,output in enumerate(outputs.tolist()):
        if EOS in output:
            output=output[:output.index(EOS)]
            stopped+=1
        states=[b-int(ALPHABET[0]) for a,b in zip(output,output[1:]) if a==BAR and b in ALPHABET[:8]]
        finals=[b-int(ALPHABET[0]) for a,b in zip(output,output[1:]) if a==FINAL and b in ALPHABET[:8]]
        emit_counts.append(len(states))
        has_answer+=bool(finals)
        final_ok+=bool(finals and finals[-1]==gold[i,-1])
        exact+=states==gold[i].tolist()
        prev=initial[i]
        for j,actual in enumerate(states[:rounds]):
            value=prev
            for m in range(ops[i,j]):
                value=maps[i,m,value]
            counts[j]+=np.array([1,int(actual==gold[i,j]),int(actual==value)])
            prev=actual
    return {"final":int(final_ok),"all_states":int(exact),"valid_answers":has_answer,"stopped":stopped,
            "emitted_median":float(np.median(emit_counts)),"emitted_at_least_expected":int((np.array(emit_counts)>=rounds).sum()),
            "slot_columns":["present","global_correct","local_correct"],"slots":counts.tolist()}


def run(arm,seed):
    net=model(arm,ROOT/f"{arm}-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15) if arm=="static21" else ()
    result={}
    for rounds in (8,24,48):
        for h in (2,5):
            pre,gold,start,ops,maps=problem("8",rounds,h)
            free=generate(net,skip,pre,rounds)
            first=np.column_stack((np.full(N,BAR),ALPHABET[gold[:,0]]))
            continued=generate(net,skip,np.column_stack((pre,first)),rounds-1)
            result[f"{rounds}/{h}"]={"free":judge(free,gold,start,ops,maps),
                                    "given_first":judge(np.column_stack((first,continued)),gold,start,ops,maps)}
    write_json(ROOT/"transfer"/f"start-{arm}-{seed}.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.arm,a.seed)
