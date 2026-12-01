"""Verify the token-level semantics and accounting of the finite curriculum streams."""
from collections import Counter
import json

import numpy as np
from tokenizers import Tokenizer

from native_reader_pointer import A, BAR, DEV, EOS, FINAL, P, ROOT as BASE, TEST, ZERO, make_batch, training_batch, write_json
from native_reader_pointer_curriculum import DEV_SPLIT, HINT, LOOKUP, ROOT, TEST_SPLIT, batch


def check_example(prefix, answer, maps, start):
    instructions = prefix[49:-1]
    seen_hints = 0
    state = int(start)
    outputs = []
    for op in instructions:
        if prefix[48]==LOOKUP:
            table = int(op-ZERO-1)
            assert 0 <= table < 5
            state = maps[table,state]
        elif op==HINT:
            state = maps[seen_hints,state]
            seen_hints += 1
        else:
            depth = int(op-ZERO)
            assert 0 <= seen_hints < depth <= 5 and prefix[48]==P
            for j in range(seen_hints,depth):
                state = maps[j,state]
            seen_hints = 0
        outputs.extend([BAR,ZERO+int(state)])
    assert seen_hints==0 and outputs+[FINAL,ZERO+int(state),EOS]==answer.tolist()


def audit():
    tokenizer=Tokenizer.from_file("results/native-reader/tokenizer.json")
    assert tokenizer.encode("H",add_special_tokens=False).ids==[HINT]
    assert tokenizer.encode("Q",add_special_tokens=False).ids==[LOOKUP]
    splits=[(DEV_SPLIT,128),(TEST_SPLIT,256),(DEV,96),(TEST,256)]
    groups=[{m.astype("u1").tobytes() for m in make_batch(s,0,n,8,1)[4]} for s,n in splits]
    assert len(set.union(*groups))==sum(map(len,groups))
    heldout=set.union(*groups)
    streams={}
    for seed in (11,29):
        stats=Counter()
        stages={}
        for step in range(4608):
            prefix,answer,states,_,maps,start=batch(step,seed)
            old=training_batch(step,seed)
            assert prefix.shape==old[0].shape and answer.shape==old[1].shape
            assert np.array_equal(prefix[:,:48],old[0][:,:48])
            assert np.array_equal(maps,old[4]) and np.array_equal(start,old[5])
            assert all(m.astype("u1").tobytes() not in heldout for m in maps)
            named=prefix[:,48]==LOOKUP
            ops=prefix[:,49:-1]
            hints=(ops==HINT)
            assert not hints[named].any()
            if step>=4096:
                assert not hints.any()
            if step%61==0 or step in (895,896,2399,2400,3199,3200,4095,4096,4607):
                for i in range(len(prefix)):
                    check_example(prefix[i],answer[i],maps[i],start[i])
                    stats["verified_programs"]+=1
            stats["input_tokens"]+=prefix.size+answer.size-len(prefix)
            stats["supervised_tokens"]+=answer.size
            stats["examples"]+=len(prefix)
            phase=next(e for e in (896,2400,3200,4096,4608) if step<e)
            part=stages.setdefault(str(phase),Counter())
            part["programs"]+=len(prefix)
            part["named_programs"]+=int(named.sum())
            part["chain_programs"]+=int((~named).sum())
            part["hint_digits"]+=int(hints.sum())
            part["all_state_digits"]+=ops.size
            for j in range(5):
                part[f"direct_{chr(65+j)}"]+=int((ops[named]==ZERO+j+1).sum())
        reference=json.loads((BASE/f"static21-{seed}"/"extended.json").read_text())
        assert stats['input_tokens']==reference['tokens'] and stats['supervised_tokens']==reference['target_tokens']
        streams[seed]={"totals":stats,"stages":stages}
    write_json(ROOT/"audit.json",{"streams":streams,"prior_and_new_eval_maps_disjoint":True,
                                 "training_eval_overlap":0,"identical_training_maps_and_initial_states":True})
if __name__=="__main__":
    audit()
