"""Frozen E4B sublayer interventions paired with the original whole-block pilot."""
import argparse
import random
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch

from gemma_e4b_pilot import MASKS, RUN as PILOT, SEED, generate, model, read, setup_arm, write
from experiment import cache_equal, shared_equal

RUN = PILOT / "components"
MASK_NAMES = ("late4", "spread8")
MODES = {"scale": (), "ple": ("ple",), "ffn": ("mlp", "ple"),
         "attn": ("self_attn", "ple"), "full": ("self_attn", "mlp", "ple")}
ARMS = [f"{weights}-{mask}-{mode}" for mask in MASK_NAMES
        for weights, modes in (("raw", ("scale","ple","ffn","attn")),
                                ("tuned", ("scale","ple","ffn","full"))) for mode in modes]


def component(layer, include, hidden_states, per_layer_input=None, **kwargs):
    h = hidden_states
    if "self_attn" in include:
        a, _ = layer.self_attn(hidden_states=layer.input_layernorm(h), **kwargs)
        h = h + layer.post_attention_layernorm(a)
    if "mlp" in include:
        h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
    if "ple" in include:
        g = layer.act_fn(layer.per_layer_input_gate(h))
        h = h + layer.post_per_layer_input_norm(layer.per_layer_projection(g * per_layer_input))
    return h * layer.layer_scalar


def path(probe, arm, oracle=False):
    if arm == "native" or arm.count("-") == 1:
        return setup_arm(probe,arm)
    weights, mask, mode = arm.split("-")
    base = setup_arm(probe,f"{weights}-{mask}")
    @contextmanager
    def apply():
        with ExitStack() as stack:
            stack.enter_context(base())
            for i in MASKS[mask]:
                layer = probe.layers[i]
                assert not layer.enable_moe_block and layer.hidden_size_per_layer_input
                if oracle or mode=="full":
                    stack.enter_context(patch.object(layer,"forward",type(layer).forward.__get__(layer)))
                    if oracle:
                        for name, norm in [("self_attn","post_attention_layernorm"),
                                           ("mlp","post_feedforward_layernorm"),("ple","post_per_layer_input_norm")]:
                            if name not in MODES[mode]:
                                stack.enter_context(patch.object(getattr(layer,norm),"forward",torch.zeros_like))
                else:
                    stack.enter_context(patch.object(layer,"forward",partial(component,layer,MODES[mode])))
            yield
    return apply


def register():
    p = read(PILOT/"design.json")
    if (RUN/"design.json").exists(): raise FileExistsError(RUN)
    write(RUN/"design.json",{**p,"arms":ARMS,"masks":{m:MASKS[m] for m in MASK_NAMES},
          "primary":"paired scale->ple and ple->ffn with same weights and mask",
          "modes":MODES,"source_pilot":"frozen 48-question panel and old raw/tuned identity outputs",
          "end_to_end":"native vs raw-spread8-ffn, first 12 primary questions, singleton, identical EOS and cap, synchronized wall clock, excluding loading"})
    write(RUN/"gold.json",read(PILOT/"gold.json"))


def evaluate(panel):
    rows=read(RUN/"design.json")["panels"][panel]
    probe,tok=model()
    for arm in ARMS:
        route=None
        for j in range(0,len(rows),4):
            out=RUN/"raw"/panel/arm/f"{j:02}.json"
            out.parent.mkdir(parents=True,exist_ok=True)
            lock=out.with_suffix(".lock")
            if out.exists(): continue
            try: lock.touch(exist_ok=False)
            except FileExistsError: continue
            try:
                if route is None: route=path(probe,arm)
                write(out,generate(probe,tok,rows[j:j+4],route))
            finally:
                lock.unlink(missing_ok=True)
        del route


@torch.inference_mode()
def latency():
    probe,_=model()
    rows=read(RUN/"design.json")["panels"]["primary"]
    ids=torch.tensor([sum([r["prompt"] for r in rows],[])],device=probe.device)
    arms=["native", *(f"raw-{m}" for m in MASK_NAMES),*(a for a in ARMS if a.startswith("raw"))]
    routes={a:path(probe,a) for a in arms}
    checks={}
    for a in ARMS:
        _,m,mode=a.split("-")
        counts=Counter()
        with ExitStack() as s:
            s.enter_context(path(probe,a)())
            for i in MASKS[m]:
                for branch,module in [("mlp",probe.layers[i].mlp),("self_attn",probe.layers[i].self_attn),
                                      ("ple",probe.layers[i].per_layer_input_gate)]:
                    def count(_mod,_args,name=branch): counts.update([name])
                    s.enter_context(module.register_forward_pre_hook(count))
            short=probe.forward(ids[:,:24])
        with path(probe,a,oracle=True)():
            slow=probe.forward(ids[:,:24])
        assert torch.equal(short.logits,slow.logits),a
        assert counts==Counter({b:len(MASKS[m]) for b in MODES[mode]}),(a,counts)
        base=probe.forward(ids[:,:24])
        assert cache_equal(short.past_key_values,base.past_key_values) and shared_equal(short.shared_kv_states,base.shared_kv_states)
        recovery=probe.forward(ids[:,24:25],cache=short.past_key_values)
        expected=probe.forward(ids[:,24:25],cache=base.past_key_values)
        assert torch.equal(recovery.logits,expected.logits)
        checks[a]={"counts":counts,"equal_zeroed_residual_reference":True,"restored_native_logits_equal":True}
    write(RUN/"checks.json",{"routes":checks,"scalars":{i:probe.layers[i].layer_scalar.item() for i in MASKS["spread8"]}})
    rng=random.Random(SEED)
    times={a:[] for a in arms}
    for rep in range(6):
        rng.shuffle(arms)
        for a in arms:
            cache=probe.forward(ids[:,:64]).past_key_values
            with routes[a]():
                torch.cuda.synchronize()
                start=time.perf_counter()
                for j in range(32):
                    cache=probe.forward(ids[:,64+j:65+j],cache=cache).past_key_values
                torch.cuda.synchronize()
                if rep: times[a].append(1000*(time.perf_counter()-start)/32)
    write(RUN/"latency.json",{"ms_per_token":times,"gpu":torch.cuda.get_device_name(),"batch":1,"steps":32,"prefill":64})


@torch.inference_mode()
def end_to_end(offset):
    probe,tok=model()
    rows=read(RUN/"design.json")["panels"]["primary"][:12]
    arms=["native","raw-spread8-ffn"]
    routes={a:path(probe,a) for a in arms}
    for a in arms:
        with routes[a](): probe.forward(torch.tensor([rows[0]["prompt"]],device=probe.device))
    for idx in range(offset,len(rows),4):
        order=arms if idx%2==0 else arms[::-1]
        for a in order:
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=generate(probe,tok,[rows[idx]],routes[a])[0]
            torch.cuda.synchronize()
            out.update(seconds=time.perf_counter()-start,gpu=torch.cuda.get_device_name())
            write(RUN/"end-to-end"/a/f"{idx:02}.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for name in ("register","latency"): sub.add_parser(name)
    sub.add_parser("eval").add_argument("panel",choices=["primary","replication"])
    sub.add_parser("e2e").add_argument("offset",type=int,choices=range(4))
    args=p.parse_args()
    if args.mode=="register": register()
    elif args.mode=="eval": evaluate(args.panel)
    elif args.mode=="e2e": end_to_end(args.offset)
    else: latency()
