"""Teach individual tables and fade emitted intermediate lookup states at fixed token budget."""
import argparse

import numpy as np

from native_reader_pointer import (A, BATCH, ROOT as BASE, TRAIN, ZERO, make_batch,
                                   train, training_spec)

ROOT = BASE / "curriculum"
LOOKUP = A + ord("Q") - ord("A")
HINT = A + ord("H") - ord("A")
DEV_SPLIT, TEST_SPLIT = 831529, 651743


def schedule(step):
    """Named-lookup share, largest chain, probability of exposing each intermediate."""
    if step < 896:
        return 1., 1, 0.
    if step < 2400:
        return .18, 2, .98 * (1 - (step-896)/1504)
    if step < 3200:
        return .16, 3, .85 * (1 - (step-2400)/800)
    if step < 4096:
        return .12, 5, .85 * (1 - (step-3200)/896)
    return .12, 5, 0.


def chain_program(rng, rounds, phase_depth, hint_prob):
    # H requests the next intermediate state. The numeric instruction closing
    # the group applies the remaining tables, including the last one.
    codes, intervals = [], []
    choices = {2:([1,2],[.18,.82]), 3:([1,2,3],[.15,.30,.55]),
               5:([1,2,3,4,5],[.22,.22,.16,.10,.30])}
    depths, weights = choices[phase_depth]
    draws = rng.choice(depths, size=rounds, p=weights)
    exposed = rng.random((rounds,4))
    for ix,depth in enumerate(draws):
        slots = rounds-len(codes)
        if not slots:
            break
        n = min(int((exposed[ix,:depth-1] < hint_prob).sum()), slots-1)
        for table in range(n):
            codes.append(HINT)
            intervals.append((table,table+1))
        codes.append(ZERO+depth)
        intervals.append((n,depth))
    return codes, intervals


def batch(step, seed):
    rounds, density = training_spec(step,seed)
    old = make_batch(TRAIN,step,BATCH,rounds,density,seed=seed)
    prefix, target, states, hops, maps, initial = old
    look_fraction, depth, hint_prob = schedule(step)
    rng = np.random.default_rng([TRAIN,step,seed,87991])
    mode = rng.random(BATCH)
    first = np.zeros((BATCH,rounds),dtype=int)
    stop = hops.copy()
    for i,u in enumerate(mode):
        if u < look_fraction:
            prefix[i,48] = LOOKUP
            table = rng.integers(5,size=rounds)
            if step < 320 and rng.random() < .5:
                table[:] = table[0]
            first[i], stop[i] = table, table+1
            prefix[i,49:-1] = ZERO + table + 1
        elif step < 4096 or u < .55:
            codes, intervals = chain_program(rng,rounds,depth,hint_prob)
            prefix[i,49:-1] = codes
            first[i],stop[i] = np.array(intervals).T
        # The other late examples use the original unhinted target programs.
    rows = np.arange(BATCH)
    state = initial.copy()
    for t in range(rounds):
        for j in range(5):
            use = (first[:,t] <= j) & (j < stop[:,t])
            state = np.where(use, maps[rows,j,state],state)
        states[:,t] = state
    target[:,1:-3:2], target[:,-2] = ZERO+states,ZERO+states[:,-1]
    return prefix,target,states,stop-first,maps,initial


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=["static21","full36"])
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--extend",action="store_true")
    args=p.parse_args()
    args.replay=False
    train(args,run_root=ROOT,batch_fn=batch)
