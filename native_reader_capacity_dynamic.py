"""Report fine-tuning of converged 12.8 Mbit FFN=1d checkpoints, with a template-routed dynamic 36-layer arm.

No memory pre-training is repeated. Each arm starts from a finished WSD run (seed 147) and runs the
copy-first report curriculum (copy only, then 2/4/6 hidden fields, then 6) with queries-packed fact
replay on every fourth step.

Arms
  fixed26   static26 weights, 26 layers everywhere.
  fixed36   full36 weights, 36 layers everywhere.
  dynamic   full36 weights. Positions that predict a closed-book value (report recall slots and every
            replayed fact) run all 36 layers; template, field names, copied values and EOS skip the 15
            middle Readers (21 layers). An optional fraction of other supervised positions uses full
            depth during training. Shared KV is written before routing.

Evaluation (dev during training, test at the end): single-fact recall, free-generation reports. The
dynamic arm is scored with the template route (deep exactly at hidden-value slots), all-short,
all-full, and 8 random routes with the same number of deep steps per report.
"""
import argparse
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
from native_reader_capacity_ffn import narrow_factory
from native_reader_dense_train import store_weights
from native_reader_pointer import write_json
from native_reader_route_eval import generate

SEED = 147
ENTITIES = 40000
BASE = cap.ROOT/f"d192-n{ENTITIES}-s{SEED}"
SOURCES = {"fixed26": ("static26", "ffn1-split-wsdstable"), "fixed36": ("full36", "ffn1-ref-wsdstable"),
           "dynamic": ("full36", "ffn1-ref-wsdstable")}
OUT = BASE/"report-dynamic"
RANDOM_ROUTES = 8
REPORT_POOL = None      # entities allowed in training reports (None = all)
HELD_OUT = None         # entities never shown in training reports, scored separately


def configure(entities, fmt, seed=147, recipe36="ref"):
    """Point at a multi-format pre-training run (native_reader_capacity_multiformat) and hold out entities."""
    global SEED, ENTITIES, BASE, SOURCES, OUT, REPORT_POOL, HELD_OUT
    from native_reader_capacity_multiformat import held_out
    SEED, ENTITIES = seed, entities
    BASE = cap.ROOT/f"d192-n{entities}-s{SEED}"
    SOURCES = {"fixed26": ("static26", f"ffn1-split-fmt-{fmt}"), "fixed36": ("full36", f"ffn1-{recipe36}-fmt-{fmt}"),
               "dynamic": ("full36", f"ffn1-{recipe36}-fmt-{fmt}")}
    OUT = BASE/f"report-dynamic-fmt-{fmt}"
    every = np.arange(entities)
    REPORT_POOL, HELD_OUT = every[~held_out(every)], every[held_out(every)]


def load(arm, start):
    model_arm, branch = SOURCES[arm]
    path = BASE/branch/model_arm/f"e{start:04d}.safetensors"
    net = narrow_factory(1.0)(model_arm, SEED)
    net.load_state_dict(load_file(str(path)))
    return net.cuda(), path


def skip_of(arm, short=False):
    if arm == "fixed26":
        return cap.SHAPE.middle(10)
    return cap.SHAPE.middle(15) if short else ()


def replay_batch(db, rng, size, style="queries"):
    """Fact replay. queries: the pre-training packing (no values in context). autoregressive: every
    attribute is followed by its true value, so later queries see value tokens in context."""
    entity = rng.integers(len(db), size=size)
    attrs = rng.random((size, cap.ATTRIBUTES)).argsort(1)
    ids = cap.make_drill(db, entity, attrs)
    if style == "autoregressive":
        return ids[:, :-1], ids[:, 1:][:, 4::2], slice(4, None, 2)
    inputs = np.column_stack((ids[:, :4], ids[:, 4::2]))
    return inputs, ids[:, 5::2], slice(4, None)


@torch.inference_mode()
def context_recall(net, db, skip):
    """Autoregressive drill on 256 fixed entities: recall with true values already in context."""
    rng = np.random.default_rng(4242)
    entity = rng.integers(len(db), size=256)
    ids = cap.make_drill(db, entity, rng.random((256, cap.ATTRIBUTES)).argsort(1))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(torch.from_numpy(ids[:, :-1]).cuda(), skip).argmax(-1).cpu().numpy()[:, 4::2]
    ok = pred == ids[:, 5::2]
    return dict(correct=int(ok.sum()), count=int(ok.size), first=int(ok[:, 0].sum()), last8=int(ok[:, -8:].sum()))


def report_cases(db, split, count, entities=None):
    if entities is None:
        ids, weights, _ = cap.report_cases(db, SEED, split, count)
        return ids, weights
    rng = np.random.default_rng([615733, SEED, 0 if split == "dev" else 1, len(entities)])
    chosen = rng.choice(entities, min(len(entities), count), replace=False)
    attrs = rng.random((len(chosen), cap.ATTRIBUTES)).argsort(axis=-1)[:, :cap.REPORT_FIELDS]
    return cap.make_report(db, chosen, attrs, rng, split)


@torch.inference_mode()
def report_scores(net, db, split, skip, plan_fn=None, count=256, entities=None, gen_kwargs=None):
    """Score free-generation reports with an optional fixed or learned route."""
    ids, weights = report_cases(db, split, count, entities)
    totals = dict(exact=0, all_recalled=0, recalled=0, copied=0, eos=0, count=len(ids), deep_steps=0, steps=0)
    first_error_routes = {} if gen_kwargs is not None else None
    for start in range(0, len(ids), 64):
        sl = slice(start, start+64)
        prompt, gold = ids[sl, :cap.PREFIX], ids[sl, cap.PREFIX:]
        limit = gold.shape[1]+4
        if gen_kwargs is not None:
            result, routes = generate(net, prompt, limit, **gen_kwargs)
        elif plan_fn is None:
            result, routes = generate(net, prompt, limit, skipped=len(skip))
        else:
            result, routes = generate(net, prompt, limit, short_plan=plan_fn(weights[sl], limit))
        for row, route, wanted, importance in zip(result, routes, gold, weights[sl]):
            eos = np.flatnonzero(row == cap.EOS)
            if eos.size:
                row, route = row[:eos[0]+1], route[:eos[0]+1]
                totals["eos"] += 1
            totals["steps"] += len(row)
            totals["deep_steps"] += int((~route[:len(row)]).sum()) if (plan_fn is not None or gen_kwargs) else \
                (len(row) if not skip else 0)
            exact = np.array_equal(row, wanted)
            totals["exact"] += int(exact)
            if first_error_routes is not None and not exact:
                common = min(len(row), len(wanted))
                errors = np.flatnonzero(row[:common] != wanted[:common])
                if errors.size:
                    at = errors[0]
                    kind = "eos" if wanted[at] == cap.EOS else {6: "closed", 3: "copy"}.get(importance[at], "format")
                    depth = "short" if route[at] else "deep"
                    reason = f"{kind}_{depth}"
                else:
                    reason = "length"
                first_error_routes[reason] = first_error_routes.get(reason, 0) + 1
            outcomes = []
            for attr in wanted[::4][:-1]:
                at = np.flatnonzero(row == attr)
                field = np.flatnonzero(wanted == attr)[0]//4
                goal = wanted[4*field:4*field+4]
                target = goal[(goal >= cap.VALUE) & (goal < cap.VALUE+cap.VALUES)][0]
                good = False
                if at.size == 1:
                    tail = row[at[0]+1:]
                    stop = np.flatnonzero((tail == cap.STOP) | (tail == cap.EOS)
                                          | ((tail >= cap.ATTR) & (tail < cap.ATTR+cap.ATTRIBUTES)))
                    block = tail[:stop[0]] if stop.size else tail
                    guesses = block[(block >= cap.VALUE) & (block < cap.VALUE+cap.VALUES)]
                    good = guesses.size == 1 and guesses[0] == target
                if (importance[4*field:4*field+4] == 6).any():
                    outcomes.append(good)
                else:
                    totals["copied"] += int(good)
            totals["recalled"] += int(sum(outcomes))
            totals["all_recalled"] += int(all(outcomes))
    totals["closed_total"] = len(ids)*cap.RECALL_POSITIONS
    totals["copied_total"] = len(ids)*(cap.REPORT_FIELDS-cap.RECALL_POSITIONS)
    totals["deep_fraction"] = totals["deep_steps"]/max(totals["steps"], 1)
    if first_error_routes is not None:
        totals["first_error_routes"] = first_error_routes
    return totals


def keyed_report(db, entity, attrs, rng, hidden, p_key, *, mix="field"):
    """Plain report from cap.make_report, then copy the entity key (HI, LO) in front of each field with
    probability p_key. Key copies are ordinary outputs (weight 1): emitting them makes the model attend
    to the prompt key, and each keyed field's value then sits next to a local key. Rows are padded after
    EOS with BOS at weight 0. Returns inputs, labels (from PREFIX-1), weights and the recall-slot mask."""
    ids, importance = cap.make_report(db, entity, attrs, rng, "train", hidden)
    choices = 1 if mix == "sample" else cap.REPORT_FIELDS
    keyed = np.broadcast_to(
        rng.random((len(entity), choices)) < p_key, (len(entity), cap.REPORT_FIELDS)
    )
    width = cap.PREFIX + 6*cap.REPORT_FIELDS + 1
    seq = np.full((len(entity), width), cap.BOS, dtype=np.int64)
    weight = np.zeros((len(entity), width-cap.PREFIX), dtype=np.float32)
    seq[:, :cap.PREFIX] = ids[:, :cap.PREFIX]
    out = ids[:, cap.PREFIX:]
    for r in range(len(entity)):
        tokens, w = [], []
        for k in range(cap.REPORT_FIELDS):
            if keyed[r, k]:
                tokens += [ids[r, 2], ids[r, 3]]
                w += [1., 1.]
            tokens += list(out[r, 4*k:4*k+4])
            w += list(importance[r, 4*k:4*k+4])
        tokens.append(out[r, -1])
        w.append(importance[r, -1])
        seq[r, cap.PREFIX:cap.PREFIX+len(tokens)] = tokens
        weight[r, :len(w)] = w
    return seq[:, :-1], seq[:, 1:][:, cap.PREFIX-1:], weight, weight == 6


def key_probability(step, steps, hold=704, decay_steps=None):
    """Keep keys through the transition, then anneal linearly to zero."""
    if hold is None or step <= hold:
        return 1.
    end = int(.7*steps) if decay_steps is None else hold + decay_steps
    return max(0., 1. - (step - hold) / max(end - hold, 1))


def non_closed_report_positions(inputs, labels, importance, recall_slots):
    keys = inputs[:, None, 2:4]
    current = inputs[:, cap.PREFIX-1:]
    is_key = ((current[..., None] == keys) | (labels[..., None] == keys)).any(axis=-1)
    return (importance > 0) & ~recall_slots & ~is_key


def template_plan(importance, limit):
    """Short everywhere except the step that emits a hidden (closed-book) value."""
    plan = np.ones((len(importance), limit), dtype=bool)
    plan[:, :importance.shape[1]] = importance != 6
    return plan


def random_plan(seed):
    def plan_fn(importance, limit):
        rng = np.random.default_rng([seed, int(importance.sum())])
        plan = np.ones((len(importance), limit), dtype=bool)
        deep = (importance == 6).sum(1)
        for i, k in enumerate(deep):
            plan[i, rng.choice(importance.shape[1], k, replace=False)] = False
        return plan
    return plan_fn


def evaluate(net, arm, db, split, full=False):
    ev = deepcopy(net).to(dtype=torch.bfloat16).eval()
    device = torch.device("cuda")
    if arm != "dynamic":
        skip = skip_of(arm)
        result = dict(single=cap.independent_recall(ev, skip, db, SEED, split, device),
                      context=context_recall(ev, db, skip))
        if HELD_OUT is None:
            result["report"] = report_scores(ev, db, split, skip)
        else:
            result["report"] = report_scores(ev, db, split, skip, entities=REPORT_POOL)
            result["report_heldout"] = report_scores(ev, db, split, skip, entities=HELD_OUT)
        return result
    result = dict(single_full=cap.independent_recall(ev, (), db, SEED, split, device),
                  single_short=cap.independent_recall(ev, skip_of(arm, True), db, SEED, split, device),
                  context=context_recall(ev, db, ()),
                  report_template=report_scores(ev, db, split, (), template_plan, entities=REPORT_POOL),
                  report_short=report_scores(ev, db, split, skip_of(arm, True), entities=REPORT_POOL),
                  report_full=report_scores(ev, db, split, (), entities=REPORT_POOL))
    if HELD_OUT is not None:
        result["report_template_heldout"] = report_scores(ev, db, split, (), template_plan, entities=HELD_OUT)
        result["report_full_heldout"] = report_scores(ev, db, split, (), entities=HELD_OUT)
    if full:
        result["report_random"] = [report_scores(ev, db, split, (), random_plan(9001+i), entities=REPORT_POOL)
                                   for i in range(RANDOM_ROUTES)]
    return result


def summary(result):
    def r(x):
        return f"exact {x['exact']} recalled {x['recalled']}/{x['closed_total']} copied {x['copied']}/{x['copied_total']}"
    if "report" in result:
        held = f" | held-out {r(result['report_heldout'])}" if "report_heldout" in result else ""
        return (f"single {result['single']['correct']} context {result['context']['correct']}/8192"
                f" | {r(result['report'])}{held}")
    return (f"single full {result['single_full']['correct']} short {result['single_short']['correct']}"
            f" context {result['context']['correct']}/8192 | "
            f"template {r(result['report_template'])} deep {result['report_template']['deep_fraction']:.3f} | "
            f"short {r(result['report_short'])} | full {r(result['report_full'])}"
            + (f" | held-out template {r(result['report_template_heldout'])}" if "report_template_heldout" in result else ""))


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if a.cuda_graphs and torch.version.hip:
        torch.backends.cuda.preferred_blas_library("cublas")
    db = cap.fact_table(ENTITIES, SEED)
    net, source = load(a.arm, a.start)
    key_suffix = {"field": "-keyed", "sample": "-keyed-sample"}[a.keyed_mix] if a.keyed else ""
    if a.keyed_ce_trigger is not None:
        key_suffix += f"-trigger{a.keyed_ce_trigger:g}-decay{a.keyed_decay_steps}"
    if a.copy_weight_on_key_decay is not None:
        key_suffix += f"-copy-on-decay{a.copy_weight_on_key_decay:g}"
    if a.copy_only_mix_on_key_decay:
        key_suffix += f"-copy-mix{a.copy_only_mix_on_key_decay:g}"
    if a.copy_only_mix:
        key_suffix += f"-copy-mix-start{a.copy_only_mix:g}"
    if a.keyed_pilot_steps is not None:
        key_suffix += f"-pilot{a.keyed_pilot_steps}"
    if a.keyed_startup_lr is not None:
        key_suffix += f"-startlr{a.keyed_startup_lr:g}"
    depth_suffix = ""
    if a.non_closed_deep_rate:
        depth_suffix = f"-nonclosed-deep{a.non_closed_deep_rate:g}"
        if a.non_closed_deep_scope == "format-eos":
            depth_suffix += "-format-eos"
    out = OUT/(f"{a.arm}-from-e{a.start}-lr{a.lr:g}" + (f"-s{a.steps}" if a.steps != 3072 else "") + key_suffix
               + (f"-copy{a.copy_steps}w{a.copy_weight:g}" if (a.copy_steps, a.copy_weight) != (384, 4.) else "")
               + (f"-src{a.recipe36}" if a.recipe36 != "ref" and a.arm != "fixed26" else "")
               + (f"-replay-{a.replay}" if a.replay != "queries" else "")
               + (f"-replay-every{a.replay_every}" if a.replay_every != 4 else "")
               + depth_suffix
               + ("-graph" if a.cuda_graphs else ""))
    out.mkdir(parents=True, exist_ok=True)
    curve = out/"curve.jsonl"
    if curve.exists():
        raise FileExistsError(curve)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .95), weight_decay=a.weight_decay, fused=True)
    skip = skip_of(a.arm)
    captured = cap.CUDABackward(net, skip, opt, return_token_losses=True) if a.cuda_graphs else None
    c = a.copy_steps
    key_hold = min(c + 320, int(.7*a.steps) - 1) if a.keyed_mix == "sample" else 704
    keyed_decay_start = None if a.keyed_ce_trigger is not None else key_hold
    keyed_decay_steps = a.keyed_decay_steps if a.keyed_ce_trigger is not None else None
    pilot_ce = math.log(cap.VALUES) - .5
    format_only = a.non_closed_deep_scope == "format-eos"
    exposure_start = c + 1 if format_only else 1
    if a.keyed_ce_trigger is not None:
        key_schedule = f"p=1 until keyed closed CE <= {a.keyed_ce_trigger:g} after warmup, then linear decay over {keyed_decay_steps} steps"
    else:
        key_schedule = f"p=1 through step {key_hold}, then linear to 0 at 70% of steps" if a.keyed else None
    write_json(out/"design.json", dict(arm=a.arm, source=str(source), start_exposure=a.start, steps=a.steps,
                                       batch=a.batch, lr=a.lr, final_lr=a.lr*.01, weight_decay=a.weight_decay,
                                       schedule="48-step warmup, cosine to 1%", replay_every=a.replay_every,
                                       curriculum=f"copy-only <={a.copy_steps}, hidden 2/4/6 for the next 320, then 6",
                                       copy_weight=a.copy_weight,
                                       copy_weight_on_key_decay=a.copy_weight_on_key_decay,
                                       copy_only_mix_on_key_decay=a.copy_only_mix_on_key_decay,
                                       copy_only_mix=a.copy_only_mix,
                                       keyed_pilot_steps=a.keyed_pilot_steps, keyed_startup_lr=a.keyed_startup_lr,
                                       keyed_pilot_continue_ce=pilot_ce if a.keyed_pilot_steps is not None else None,
                                       replay=a.replay, keyed=a.keyed, keyed_mix=a.keyed_mix if a.keyed else None,
                                       pretrain_formats=a.fmt, cuda_graphs=a.cuda_graphs,
                                       non_closed_deep_rate=a.non_closed_deep_rate,
                                       non_closed_deep_scope=a.non_closed_deep_scope,
                                       non_closed_deep_start=exposure_start if a.non_closed_deep_rate else None,
                                       keyed_ce_trigger=a.keyed_ce_trigger,
                                       held_out_entities=None if HELD_OUT is None else len(HELD_OUT),
                                       key_schedule=key_schedule,
                                       params=sum(p.numel() for p in net.parameters()),
                                       host=os.uname().nodename, device=torch.cuda.get_device_name()))
    start_eval = evaluate(net, a.arm, db, "dev")
    with curve.open("a") as f:
        f.write(json.dumps(dict(step=0, dev=start_eval))+"\n")
    print("step 0", summary(start_eval), flush=True)
    counts = dict(replay=0, recall=0, copy=0, deep_positions=0, positions=0,
                  non_closed_eligible=0, non_closed_deep=0, non_closed_copy_deep=0, mixed_copy_reports=0)
    window = dict(copy=[0., 0], closed=[0., 0], replay=[0., 0])   # summed unweighted loss, count, per eval window
    started = time.monotonic()
    for step in range(1, a.steps+1):
        rng = np.random.default_rng([96331, step])
        after_key_decay_start = keyed_decay_start is not None and step > keyed_decay_start
        copy_weight = a.copy_weight
        if a.copy_weight_on_key_decay is not None and after_key_decay_start:
            copy_weight = a.copy_weight_on_key_decay
        if step % a.replay_every == 0:
            style = a.replay if a.replay != "mixed" else (
                "queries" if step % (2*a.replay_every) == 0 else "autoregressive"
            )
            inputs, labels, select = replay_batch(db, rng, a.batch, style)
            weights = None
            deep = np.zeros(inputs.shape, dtype=bool)
            deep[:, select] = True
            counts["replay"] += labels.size
        else:
            entity = (rng.integers(len(db), size=a.batch) if REPORT_POOL is None
                      else REPORT_POOL[rng.integers(len(REPORT_POOL), size=a.batch)])
            attrs = rng.random((a.batch, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
            hidden = 0 if step <= c else int(rng.choice((2, 4, 6))) if step <= c+320 else cap.RECALL_POSITIONS
            key_rate = (key_probability(step, a.steps, keyed_decay_start, keyed_decay_steps)
                        if a.keyed and step > c else 0.)
            hidden_per_report, key_per_report = hidden, key_rate
            mixed_copies = 0
            copy_only_mix = a.copy_only_mix
            if after_key_decay_start and a.copy_only_mix_on_key_decay:
                copy_only_mix = a.copy_only_mix_on_key_decay
            if hidden and copy_only_mix:
                mix_rng = np.random.default_rng([96331, step, 2])
                copy_only = mix_rng.random(a.batch) < copy_only_mix
                hidden_per_report = np.where(copy_only, 0, hidden)[:, None]
                key_per_report = np.where(copy_only, 0., key_rate)[:, None]
                mixed_copies = int(copy_only.sum())
            if key_rate > 0. or (a.keyed and a.keyed_mix == "field" and step > c):
                inputs, labels, importance, recall_slots = keyed_report(
                    db, entity, attrs, rng, hidden_per_report, key_per_report, mix=a.keyed_mix)
                select = slice(cap.PREFIX-1, None)
            else:
                ids, importance = cap.make_report(db, entity, attrs, rng, "train", hidden_per_report)
                inputs, labels, select = ids[:, :-1], ids[:, 1:][:, cap.PREFIX-1:], slice(cap.PREFIX-1, None)
                recall_slots = importance == 6
            weights = torch.from_numpy(np.where(importance == 3, copy_weight, importance)).cuda()
            deep = np.zeros(inputs.shape, dtype=bool)
            deep[:, cap.PREFIX-1:] = recall_slots
            if a.non_closed_deep_rate and step >= exposure_start:
                eligible = non_closed_report_positions(inputs, labels, importance, recall_slots)
                if format_only:
                    eligible &= importance == 1
                route_rng = np.random.default_rng([96331, step, 1])
                extra = eligible & (route_rng.random(labels.shape) < a.non_closed_deep_rate)
                deep[:, cap.PREFIX-1:] |= extra
                counts["non_closed_eligible"] += int(eligible.sum())
                counts["non_closed_deep"] += int(extra.sum())
                counts["non_closed_copy_deep"] += int((extra & (importance == 3)).sum())
            recall = (a.batch-mixed_copies)*hidden
            counts["recall"] += recall
            counts["copy"] += a.batch*cap.REPORT_FIELDS - recall
            counts["mixed_copy_reports"] += mixed_copies
        x = torch.from_numpy(np.ascontiguousarray(inputs)).cuda()
        y = torch.from_numpy(np.ascontiguousarray(labels)).cuda()
        pos = torch.arange(x.shape[1], device="cuda")[select]
        counts["positions"] += labels.size
        counts["deep_positions"] += int(deep[:, select].sum())
        fraction = step/a.steps
        lr = a.lr*min(step/48, 1.)*(.01+.99*(1+math.cos(math.pi*fraction))/2)
        if (a.keyed_startup_lr is not None and step > c and keyed_decay_start is None
                and (a.keyed_pilot_steps is None or step <= a.keyed_pilot_steps)):
            lr = a.keyed_startup_lr
        opt.param_groups[0]["lr"] = lr
        routed = torch.from_numpy(deep).cuda() if a.arm == "dynamic" else None
        if captured is None:
            opt.zero_grad(set_to_none=True)
            _, token_loss = cap.backward(net, skip, x, y, pos, weights, deep_positions=routed,
                                         return_token_losses=True)
        else:
            _, token_loss = captured(x, y, pos, weights, deep_positions=routed)
        with torch.no_grad():
            if weights is None:
                window["replay"][0] += token_loss.sum().item(); window["replay"][1] += token_loss.numel()
            else:
                per = token_loss.view_as(weights)
                for name, mark in (("copy", 3), ("closed", 6)):
                    hit = torch.from_numpy(importance == mark).cuda()
                    window[name][0] += per[hit].sum().item(); window[name][1] += int(hit.sum())
        opt.step()
        if step % a.eval_every == 0 or step == a.steps or step == a.keyed_pilot_steps:
            losses = {k: (v[0]/v[1] if v[1] else float("nan")) for k, v in window.items()}
            window = {k: [0., 0] for k in window}
            rec = dict(step=step, elapsed=round(time.monotonic()-started, 2), losses=losses,
                       lr=opt.param_groups[0]["lr"], counts=dict(counts), dev=evaluate(net, a.arm, db, "dev"))
            if a.keyed_ce_trigger is not None:
                rec["key_probability"] = key_probability(step, a.steps, keyed_decay_start, keyed_decay_steps) if step > c else 0.
                if keyed_decay_start is None and step > key_hold and losses["closed"] <= a.keyed_ce_trigger:
                    keyed_decay_start = step
                    print(f"step {step} starts key decay at closed CE {losses['closed']:.3f}", flush=True)
                rec["keyed_decay_start"] = keyed_decay_start
                rec["copy_weight"] = copy_weight
            with curve.open("a") as f:
                f.write(json.dumps(rec)+"\n")
            print(f"step {step} loss copy {losses['copy']:.3f} closed {losses['closed']:.3f} replay {losses['replay']:.3f}",
                  summary(rec["dev"]), flush=True)
            if step == a.keyed_pilot_steps and keyed_decay_start is None and not losses["closed"] < pilot_ce:
                print(f"step {step} pilot stopped above closed CE {pilot_ce:.3f}", flush=True)
                break
    store_weights(net, out/f"step-{step}.safetensors")
    final = dict(step=step, counts=counts, dev=rec["dev"], test=evaluate(net, a.arm, db, "test", full=True),
                 elapsed=time.monotonic()-started)
    write_json(out/"done.json", final)
    print("test", summary(final["test"]), flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=SOURCES)
    p.add_argument("--start", type=int, required=True,
                   help="pre-training exposure to start from (12.8 Mbit: 1000 stable, 1040 annealed)")
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--seed", type=int, default=147)
    p.add_argument("--copy-steps", type=int, default=384, help="copy-only report steps at the start")
    p.add_argument("--recipe36", choices=("ref", "split"), default="ref",
                   help="pre-training recipe of the full36 source (with --fmt)")
    p.add_argument("--copy-weight", type=float, default=4., help="loss weight of copied values")
    p.add_argument("--copy-weight-on-key-decay", type=float,
                   help="copy loss weight from the first triggered fade step through the end")
    copy_mix = p.add_mutually_exclusive_group()
    copy_mix.add_argument("--copy-only-mix-on-key-decay", type=float, default=0.,
                          help="fraction of reports replaced by unkeyed, all-copy examples from the triggered fade onward")
    copy_mix.add_argument("--copy-only-mix", type=float, default=0.,
                          help="fraction of mixed reports replaced by unkeyed, all-copy examples after copy warmup")
    p.add_argument("--fmt", choices=("multi", "queries", "multicopy", "multicopy-mixrep"),
                   help="start from a native_reader_capacity_multiformat run; hold out entities e % 10 == 9")
    p.add_argument("--steps", type=int, default=3072)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--eval-every", type=int, default=512)
    p.add_argument("--keyed", action="store_true", help="entity-key transition curriculum for report steps")
    p.add_argument("--keyed-mix", choices=("field", "sample"), default="field",
                   help="sample keyed prefixes independently per field or jointly per report")
    p.add_argument("--keyed-ce-trigger", type=float,
                   help="keep recall reports keyed after warmup until training closed-slot CE reaches this value")
    p.add_argument("--keyed-decay-steps", type=int, default=4096,
                   help="linear fade duration when --keyed-ce-trigger is set")
    p.add_argument("--keyed-pilot-steps", type=int,
                   help="finish here if keyed closed CE remains within half a nat of uniform guessing")
    p.add_argument("--keyed-startup-lr", type=float,
                   help="constant LR between copy warmup and the closed CE trigger")
    p.add_argument("--non-closed-deep-rate", type=float, default=0.,
                   help="dynamic training probability of running other supervised report positions at full depth")
    p.add_argument("--non-closed-deep-scope", choices=("all", "format-eos"), default="all",
                   help="format-eos adds depth only at syntax and EOS after copy warmup")
    p.add_argument("--cuda-graphs", action="store_true", help="capture forward/backward by batch shape")
    p.add_argument("--replay", choices=("queries", "autoregressive", "mixed"), default="queries",
                   help="fact replay format; mixed alternates autoregressive and queries")
    p.add_argument("--replay-every", type=int, default=4, help="number of optimizer steps per fact replay batch")
    args = p.parse_args()
    if args.keyed_mix == "sample" and not args.keyed:
        p.error("--keyed-mix sample requires --keyed")
    if args.keyed_ce_trigger is not None and not (
        args.keyed and 0 < args.keyed_ce_trigger < math.inf and args.keyed_decay_steps > 0
    ):
        p.error("--keyed-ce-trigger requires --keyed, a finite positive CE, and a positive decay length")
    if args.copy_weight_on_key_decay is not None and not (
        args.keyed_ce_trigger is not None and 0 < args.copy_weight_on_key_decay < math.inf
    ):
        p.error("--copy-weight-on-key-decay requires a keyed CE trigger and a finite positive weight")
    if not 0 <= args.copy_only_mix_on_key_decay <= 1 or (
        args.copy_only_mix_on_key_decay and args.keyed_ce_trigger is None
    ):
        p.error("--copy-only-mix-on-key-decay requires a keyed CE trigger and a fraction between 0 and 1")
    if not 0 <= args.copy_only_mix <= 1:
        p.error("--copy-only-mix must be between 0 and 1")
    if args.keyed_pilot_steps is not None and not (
        args.keyed_ce_trigger is not None and args.copy_steps < args.keyed_pilot_steps <= args.steps
    ):
        p.error("--keyed-pilot-steps requires a keyed CE trigger and must be after warmup within the step budget")
    if args.keyed_startup_lr is not None and not (
        args.keyed_ce_trigger is not None and 0 < args.keyed_startup_lr < math.inf
    ):
        p.error("--keyed-startup-lr requires a keyed CE trigger and a finite positive LR")
    if args.replay_every < 2:
        p.error("--replay-every must be at least 2")
    if not 0. <= args.non_closed_deep_rate <= 1.:
        p.error("--non-closed-deep-rate must be between 0 and 1")
    if args.non_closed_deep_rate and args.arm != "dynamic":
        p.error("--non-closed-deep-rate applies to the dynamic arm")
    if args.fmt is not None:
        configure(args.entities, args.fmt, args.seed, args.recipe36)
    elif args.entities != 40000 or args.seed != 147:
        raise ValueError("--entities other than 40000 or --seed other than 147 needs --fmt")
    train(args)
