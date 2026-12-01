"""Audit actual exposure, held-out maps, and semantics under the serialized layout."""
from collections import Counter
import numpy as np

from native_reader_layout import DEV, RECIPES, ROOT, TEST, design, render, training_data
from native_reader_layout_eval import MAIN, canonicalize, problem
from native_reader_pointer import A, BAR, TRAIN, ZERO, write_json
from native_reader_pointer_curriculum import batch as curriculum_batch
from native_reader_pointer_curriculum_audit import check_example


def signatures(maps):
    return {m.astype("u1").tobytes() for m in maps}


def audit():
    test_maps=signatures(problem(TEST,256,"fixed",24,2)[4])
    dev_maps=signatures(problem(DEV,96,"fixed",24,2)[4])
    assert not test_maps & dev_maps
    for rounds in (8,24,48):
        for h in (2,5):
            fixed=problem(TEST,256,"fixed",rounds,h)
            for variant in MAIN:
                pre,gold,init,ops,_=problem(TEST,256,variant,rounds,h)
                assert np.array_equal(canonicalize(pre),fixed[0])
                assert np.array_equal(gold,fixed[1]) and np.array_equal(init,fixed[2]) and np.array_equal(ops,fixed[3])
    result={}
    prior=set()
    for seed in (11,29):
        counts=Counter()
        stats={v:Counter() for v in RECIPES}
        seen=set()
        for step in range(4608):
            kind,extra,w,n=design(step,seed)
            p,y,_,_,maps,start=(x[:n] for x in curriculum_batch(step,seed))
            mixed=render(p,maps,kind,extra,np.random.default_rng([TRAIN,seed,step,70721]))
            assert np.array_equal(canonicalize(mixed),p)
            ordering=np.stack([(mixed==A+j).argmax(axis=1) for j in range(5)],axis=1).argsort(axis=1)
            assert not (ordering==[4,3,2,1,0]).all(axis=1).any()
            keys=signatures(maps)
            assert len(keys)==n and all(keys.isdisjoint(pool) for pool in (seen,test_maps,dev_maps,prior))
            seen.update(keys)
            counts[kind]+=n
            for v in RECIPES:
                e=v in ("echo","both")
                varied=v in ("layout","both")
                pt=mixed if varied else p
                raw=pt.shape[1]+y.shape[1]-1+2*e
                assert w>=raw
                stats[v].update({"positions":n*w,"actual_input_tokens":n*raw,"trailing_padding":n*(w-raw),
                                 "examples":n,"target_tokens":n*(y.shape[1]+2*e),"true_updates":n*(y.shape[1]-3)//2})
                if step%173==0 or step==4607:
                    xx,yy,*_=training_data(v,step,seed)
                    assert np.array_equal(pt,xx)
                    assert np.array_equal(yy[:,2:] if e else yy,y)
                    if e:
                        assert (yy[:,0]==BAR).all() and np.array_equal(yy[:,1],ZERO+start)
                    for i in range(2):check_example(p[i],y[i],maps[i],start[i])
        prior.update(seen)
        result[str(seed)]={"recipes":stats,"learned_layout_examples":counts,"unique_training_maps":len(seen)}
    write_json(ROOT/"audit.json",{"streams":result,"distinct_primary_test_maps":len(test_maps),"distinct_dev_maps":len(dev_maps),
        "train_dev_test_overlap":0,"all_augmented_training_prompts_decoded_back_to_canonical":True,
        "complete_reverse_order_training_examples":0})


if __name__=="__main__":
    audit()
