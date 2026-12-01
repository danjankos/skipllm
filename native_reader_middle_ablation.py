"""Ablate thirds of the optional Reader region on the established 96-item development tasks."""
import sys
from itertools import combinations
from tokenizers import Tokenizer
from native_reader_selector import BASE,ROOT,model,read
from native_reader_eval import generate
from native_reader_train import bpb
from native_reader_dense_data import dump


def measure(arm):
    net=model(arm); tok=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    tasks=read(BASE/"eval.json")["tasks"]
    thirds=[list(range(18,23)),list(range(23,28)),list(range(28,33))]
    out={}
    for size in range(4):
        for subset in combinations(range(3),size):
            skip=[i for s in subset for i in thirds[s]]
            out[",".join(map(str,subset)) or "full"]={}
            for t in ("arithmetic","tracking"):
                ans=generate(net,tok,tasks[t],skip)
                out[",".join(map(str,subset)) or "full"][t]=[a["value"] for a in ans]
    dump(ROOT/f"thirds-{arm}.json",out)


def text_cost(arm):
    net=model(arm)
    data=read(BASE/"eval.json")["c4"]
    dump(ROOT/f"c4-{arm}.json",{k:bpb(net,data,net.s.middle(k)) for k in (0,15)})


if __name__=="__main__":
    if len(sys.argv)>2 and sys.argv[2]=="--text":
        text_cost(sys.argv[1])
    else:
        measure(sys.argv[1])
