"""Paired evaluation of named reads, latent composition and free trace generation."""
import argparse

import numpy as np
import torch

from native_reader_pointer import (BAR, ROOT as BASE, ZERO, make_batch, model, write_json)
from native_reader_pointer_curriculum import DEV_SPLIT, LOOKUP, ROOT, TEST_SPLIT
from native_reader_pointer_eval import CASES, evaluate


@torch.inference_mode()
def first_digits(net, skip, split, count):
    scores = {}
    for depth in range(1,6):
        prefix, answer, _, _, maps, initial = make_batch(split,0,count,8,depth)
        for named in (False,True):
            target = maps[np.arange(count),depth-1,initial]+ZERO if named else answer[:,1]
            ids = np.column_stack((prefix,np.full(count,BAR)))
            if named:
                ids[:,48] = LOOKUP
            predicted = []
            for chunk in np.array_split(ids,max(1,(count+31)//32)):
                tensor = torch.as_tensor(chunk,device="cuda")
                predicted.extend(net(tensor,skip,last=True,last_reader_only=True)[:,0].argmax(-1).tolist())
            key = ("table-" if named else "chain-")+str(depth)
            scores[key] = (np.asarray(predicted)==target).astype(int).tolist()
    return scores


def run(a):
    source = BASE if a.recipe=="original" else ROOT
    arm_dir = f"{a.arm}-{a.seed}"
    out = ROOT/"eval"/("cut36" if a.cut36 else a.recipe)/arm_dir
    checkpoint = source/arm_dir/f"step-{a.step}.safetensors"
    net = model(a.arm,checkpoint).to(device="cuda",dtype=torch.bfloat16).eval()
    route = "short" if a.arm=="static21" or a.cut36 else "full"
    skip = net.s.middle(15) if route=="short" else ()
    split = TEST_SPLIT if a.test else DEV_SPLIT
    tag = "test" if a.test else "dev"
    count = 256 if a.test else 128
    direct = first_digits(net,skip,split,count)
    cells = {}
    if a.test:
        for rounds,density in CASES:
            data = evaluate(net,split,rounds,density,count,route)
            cells[f"{rounds}/{density}"] = data
    write_json(out/f"{tag}-{a.step}.json",{"device":torch.cuda.get_device_name(),"split":split,
        "checkpoint":str(checkpoint),"first_digits":direct,"cells":cells})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["static21","full36"])
    p.add_argument("recipe",choices=["original","curriculum"])
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--test",action="store_true")
    p.add_argument("--cut36",action="store_true",help="Evaluate the fixed 36-layer checkpoint on its 21-layer path")
    args=p.parse_args()
    if args.cut36 and args.arm!="full36":
        p.error("--cut36 requires full36 weights")
    run(args)
