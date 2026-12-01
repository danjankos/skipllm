"""Run registered final-answer routing comparisons on one available accelerator."""
import argparse
import json

from tokenizers import Tokenizer
from native_reader_data import RUN as BASE
from native_reader_dense_data import RUN, dump
from native_reader_oracle import load, canonical, exact_numeric, routed, route_prefill, oracle_design


def work(step):
    arm="elastic"
    net=load(arm,step)
    tokenizer=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    spec=json.loads(oracle_design(step).read_text())
    folder=RUN/"oracle"/f"{arm}-{step}"
    folder.mkdir(exist_ok=True,parents=True)
    for k in spec["k"]:
        for method in ("canonical","loss","entropy","exact"):
            for kind,items in spec["fresh"].items():
                result=folder/f"{kind}-{k}-{method}.json"
                lock=result.with_suffix(".lock")
                if result.exists():continue
                try:lock.touch(exist_ok=False)
                except FileExistsError:continue
                try:
                    if method in ("canonical","exact"):
                        fn=exact_numeric if method=="exact" else canonical
                        dump(result,fn(net,tokenizer,items,k,spec["p"]))
                    else:
                        curves={}
                        prefill=route_prefill(net,items,k)
                        for p in spec["p"]:
                            curves[str(p)]=routed(net,tokenizer,items,k,p,method,prefill)
                        dump(result,curves)
                        del prefill
                    print(result.name,flush=True)
                finally:lock.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("step",type=int)
    work(p.parse_args().step)
