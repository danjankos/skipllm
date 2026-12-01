"""Keep the prompt fixed and replace only the echoed state before the first update."""
import argparse
import numpy as np
import torch

from native_reader_layout import ROOT, TEST
from native_reader_layout_eval import problem
from native_reader_pointer import BAR, ZERO, model, write_json


@torch.inference_mode()
def run(recipe,seed):
    net=model("static21",ROOT/recipe/f"static21-{seed}"/"step-4608.safetensors").to(device="cuda",dtype=torch.bfloat16).eval()
    skip=net.s.middle(15)
    result={}
    for layout in ("fixed","scattered-order","reverse-scattered-order"):
        prompt,gold,start,ops,maps=problem(TEST,256,layout,24,2)
        wrong=(start+1)%8
        alternative=wrong.copy()
        for j in range(2):
            alternative=np.where(ops[:,0]>j,maps[np.arange(256),j,alternative],alternative)
        assert (alternative!=gold[:,0]).all()
        for tag,given in (("correct",start),("shifted",wrong)):
            inp=np.column_stack((prompt,np.full(256,BAR),ZERO+given,np.full(256,BAR)))
            pred=[]
            for b in np.array_split(inp,4):
                pred.extend(net(torch.as_tensor(b,device="cuda"),skip,last=True,last_reader_only=True)[:,0].argmax(-1).tolist())
            z=np.asarray(pred)
            for h in (1,2):
                keep=ops[:,0]==h
                result[f"{layout}/{tag}/{h}"]={"n":int(keep.sum()),
                    "follows_prompt":int((z[keep]==ZERO+gold[keep,0]).sum()),
                    "follows_shifted_start":int((z[keep]==ZERO+alternative[keep]).sum())}
    write_json(ROOT/"probe"/f"{recipe}-{seed}.json",{"device":torch.cuda.get_device_name(),"results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("recipe")
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.recipe,a.seed)
