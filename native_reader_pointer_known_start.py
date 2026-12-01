"""All-21 control using an exact worked example ending at the question's given initial state."""
import argparse
import time
import numpy as np
import torch

from native_reader_pointer import BAR, COLON, EOS, ZERO, model, write_json
from native_reader_pointer_curriculum import ROOT
from native_reader_pointer_handoff import decode
from native_reader_pointer_start_state import judge
from native_reader_pointer_transfer import generate, problem


@torch.inference_mode()
def initialized(net,prompt,rounds):
    # The auxiliary 8-instruction question has a valid worked first transition
    # ending at the original start s. Its next transition is the unknown first
    # transition of the real question. Only the A-predecessor of the *given* s
    # is needed for constructing the example; no reference output is used.
    aux=np.column_stack((prompt[:,:49],np.full((len(prompt),8),ZERO+1),np.full(len(prompt),COLON)))
    aux[:,50]=prompt[:,49]
    predecessor=(prompt[:,2:10]==prompt[:,47,None]).argmax(axis=1)
    aux[:,47]=ZERO+predecessor
    prefix=np.column_stack((aux,np.full(len(prompt),BAR),prompt[:,47]))
    x=torch.as_tensor(prefix,device="cuda")
    skip=net.s.middle(15)
    cache=net.allocate(len(x),x.size(1)+2)
    delim=net(x,skip,cache,0,True,last_reader_only=True)[:,0].argmax(-1)
    digit=net(delim[:,None],skip,cache,x.size(1),True,last_reader_only=True)[:,0].argmax(-1)
    first=torch.stack((delim,digit),1).cpu().numpy()
    del cache
    rest=generate(net,skip,np.column_stack((prompt,first)),rounds-1)
    return np.column_stack((first,rest))


def run(seed,device_label):
    nets={a:model(a,ROOT/f"{a}-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
          for a in ("full36","static21")}
    result={}
    for rounds in (8,24,48):
        for hard in (2,5):
            prompt,gold,start,ops,maps=problem("8",rounds,hard)
            out=initialized(nets["static21"],prompt,rounds)
            result[f"{rounds}/{hard}"]=judge(out,gold,start,ops,maps)
    prompt,gold,start,ops,maps=problem("8",24,2)
    rng=np.random.default_rng(58341)
    cases=rng.choice(len(prompt),size=16,replace=False)
    def evaluate(path,p):
        return initialized(nets["static21"],p,24) if path=="known-start" else decode(nets,path,p,24)
    paths=("known-start","full36","static21","handoff")
    for path in paths:
        evaluate(path,prompt[:1])
    timings=[]
    for repeat in range(2):
        for i in rng.permutation(cases):
            for path in rng.permutation(paths):
                torch.cuda.synchronize()
                begin=time.perf_counter()
                out=evaluate(path,prompt[i:i+1])
                torch.cuda.synchronize()
                dt=time.perf_counter()-begin
                good=judge(out,gold[i:i+1],start[i:i+1],ops[i:i+1],maps[i:i+1])["final"]
                timings.append({"id":int(i),"repeat":repeat,"path":str(path),"ms":dt*1000,"tokens":out.shape[1],"correct":good})
    write_json(ROOT/"transfer"/f"initializer-{device_label}-{seed}.json",
               {"device":torch.cuda.get_device_name(),"cases":result,"timing":timings,"aux_program_instructions":8})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--label",required=True)
    a=p.parse_args()
    run(a.seed,a.label)
