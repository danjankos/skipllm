"""Test whether unseen pointer transitions can be computed from the prompt maps."""
import argparse
import numpy as np
import torch

from native_reader_pointer import (DEV, ROOT, TEST, make_batch, model, write_json)
from native_reader_pointer_eval import CASES


@torch.inference_mode()
def audit(arm, seed, replay=False):
    out = ROOT/(("replay-" if replay else "")+f"{arm}-{seed}")
    net = model(arm, out/"step-4608.safetensors").to(device="cuda", dtype=torch.bfloat16).eval()
    skip = net.s.middle(15) if arm == "static21" else ()
    result = {}
    for rounds, density in CASES:
        prefix, target, gold, hops, _, initial = make_batch(TEST, 0, 256, rounds, density)
        prompt_ids = torch.as_tensor(np.concatenate((prefix,target[:,:-1]),axis=1),device="cuda")
        # Use modest minibatches here to permit replication on smaller devices.
        pred = torch.cat([net(x,skip)[:, -target.shape[1]:][:,1:-3:2].argmax(-1).cpu()
                          for x in prompt_ids.split(64)]).numpy()
        hits = pred == target[:,1:-3:2]
        counts = {}
        for i in range(len(gold)):
            seen = set()
            prev = initial[i]
            for j in range(rounds):
                pair = int(hops[i,j]), int(prev)
                key = f"{pair[0]}/" + ("seen" if pair in seen else "new")
                stat = counts.setdefault(key,[0,0])
                stat[0] += int(hits[i,j])
                stat[1] += 1
                seen.add(pair)
                prev = gold[i,j]
        result[f"{rounds}/{density}"] = counts
    write_json(out/"history-test.json",{"device":torch.cuda.get_device_name(),"cells":result})


@torch.inference_mode()
def first_state(arm, seed, step):
    out = ROOT / f"{arm}-{seed}"
    net = model(arm, out / f"step-{step}.safetensors").to(device="cuda", dtype=torch.bfloat16).eval()
    skip = net.s.middle(15) if arm == "static21" else ()
    counts = {}
    for depth in range(1, 6):
        prefix, target, *_ = make_batch(DEV, 1, 256, 8, depth)
        # Only the first delimiter is supplied, before any worked transition.
        ids = torch.as_tensor(np.concatenate((prefix, target[:, :1]), axis=1), device="cuda")
        pred = torch.cat([net(x, skip, last=True, last_reader_only=True)[:, 0].argmax(-1).cpu()
                          for x in ids.split(32)]).numpy()
        counts[str(depth)] = {"correct":int((pred == target[:, 1]).sum()), "n":len(pred)}
    write_json(out / f"dev-first-hop-{step}.json", {"device":torch.cuda.get_device_name(), "first_state":counts})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--first-state-step",type=int)
    a=p.parse_args()
    if a.first_state_step:
        first_state(a.arm,a.seed,a.first_state_step)
    else:
        audit(a.arm,a.seed,a.replay)
