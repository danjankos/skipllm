"""Factorial experiment with a generated initial state and variable table serialization."""
import argparse
from functools import lru_cache
import numpy as np

from native_reader_pointer import A, BAR, BATCH, BOS, ROOT as BASE, TRAIN, ZERO, train, training_spec
from native_reader_pointer_curriculum import batch as curriculum_batch
from native_reader_pointer_transfer import ALPHABET

ROOT=BASE/"echo-layout"
RECIPES=("fixed","echo","layout","both")
TEST=847261
DEV=301429


@lru_cache(maxsize=64)
def design(step,seed):
    r,_=training_spec(step,seed)
    rng=np.random.default_rng([TRAIN,seed,step,33201])
    p=.75*np.clip((step-256)/896,0.,1.)
    kind="fixed"
    if rng.random()<p:
        kind=rng.choice(["order","suffix","pad16","scattered","scattered-order","suffix-order"],
                        p=[.18,.14,.13,.13,.29,.13])
    if kind=="pad16":
        widths=(8,)*5
    elif kind in ("order","fixed"):
        widths=(0,)*5
    else:
        widths=tuple(rng.integers(0,9,size=5).tolist())
    old=52+3*r
    total=old+sum(widths)+2
    count=round(BATCH*old/total)
    return kind,widths,total,count


def width(step,seed):
    return design(step,seed)[2]


def render(prefix,maps,kind,extra,rng):
    if kind=="fixed":
        return prefix.copy()
    n=len(maps)
    order=np.tile(np.arange(5),(n,1))
    if "order" in kind:
        if kind.startswith("reverse-"):
            order=order[:,::-1].copy()
        else:
            order=rng.random((n,5)).argsort(axis=1)
            reverse=(order==np.arange(4,-1,-1)).all(axis=1)
            order[reverse]=order[reverse][:,[1,0,2,3,4]]
    starts=1+np.cumsum(np.column_stack((np.zeros(n,int),(9+np.array(extra))[order][:,:-1])),axis=1)
    dest=np.empty((n,45+sum(extra)+1),dtype=prefix.dtype)
    dest[:,0]=BOS
    rows=np.arange(n)[:,None]
    for table,k in enumerate(extra):
        slots=8+k
        fillers=ALPHABET[8+rng.random((n,8)).argsort(axis=1)[:,:k]]
        if "scatter" in kind and k:
            fill=rng.random((n,slots)).argsort(axis=1)<k
            values=np.empty((n,slots),int)
            values[fill]=fillers.ravel()
            values[~fill]=(ZERO+maps[:,table]).ravel()
        else:
            values=np.column_stack((ZERO+maps[:,table],fillers))
        at=starts[np.arange(n),np.argmax(order==table,axis=1)]
        dest[np.arange(n),at]=A+table
        dest[rows,at[:,None]+1+np.arange(slots)]=values
    return np.column_stack((dest,prefix[:,46:]))


def training_data(recipe,step,seed):
    kind,extra,_,count=design(step,seed)
    p,y,states,hops,maps,init=(a[:count] for a in curriculum_batch(step,seed))
    if recipe in ("layout","both"):
        p=render(p,maps,kind,extra,np.random.default_rng([TRAIN,seed,step,70721]))
    if recipe in ("echo","both"):
        y=np.column_stack((np.full(count,BAR),ZERO+init,y))
    return p,y,states,hops,maps,init


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["static21","full36"])
    p.add_argument("recipe",choices=RECIPES)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--extend",action="store_true")
    p.add_argument("--replication",choices=["rtx4090","mi250"])
    a=p.parse_args()
    a.replay=False
    base=ROOT/"cross-train"/a.replication if a.replication else ROOT
    train(a,run_root=base/a.recipe,batch_fn=lambda step,seed:training_data(a.recipe,step,seed),training_width=width)
