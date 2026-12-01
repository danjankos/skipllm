"""Check real takeover callbacks against independently chosen per-token routes."""

import argparse
import copy
from unittest.mock import patch

import torch

import writer_online_pulse as online
import writer_reasoning_handoff as handoff
import writer_reasoning_memory as memory
from writer_bridge import compare_cache
from writer_followup import route, save
from writer_kv23 import RUN, W8
from writer_placement import load
from writer_trial import conditional


@torch.inference_mode()
def run(site):
    model, tok = load()
    prompt = tok.encode(
        "Add the quantities and give the result.", add_special_tokens=False
    )
    word = tok.encode("a", add_special_tokens=False)[0]
    equals = tok.encode("=", add_special_tokens=False)
    assert len(equals) == 1
    # Reference writes switch when consuming the fourth output token (an equality sign).
    emitted = [word, word, word, equals[0], word, word, word, word, word, word]
    row = {"id": 0, "ids": prompt, "prefix": emitted[:6], "before": 4, "after": 6}
    batches = [
        torch.tensor([x], device=model.device)
        for x in [prompt, *([t] for t in emitted)]
    ]
    n = len(batches)
    cases = {
        "carry-before": (handoff, set(range(4, n))),
        "carry-after": (handoff, set(range(6, n))),
        "rebuild-before": (handoff, set(range(n))),
        "rebuild-after": (handoff, set(range(n))),
        "pulse-leading": (handoff, {2, 3}),
        "pulse-line": (handoff, {4, 5}),
        "pulse-trailing": (handoff, {6, 7}),
        "write-only": (memory, {4, 5}),
        "text-only": (memory, set()),
        "on-equals": (online, {4, 5}),
        "on-position": (online, {7, 8}),
    }
    checked = {}
    for arm, (module, native) in cases.items():
        refs = []
        cache = None
        for j, ids in enumerate(batches):
            with route(model, () if j in native else W8, 24):
                out = conditional(model, ids, cache)
            cache = out.past_key_values
            refs.append((out.logits[:, -1].clone(), copy.deepcopy(cache)))

        def trace(model, tok, row, step, refs=refs, arm=arm, **kw):
            actual = None
            forced = kw.get("forced_prefix", ())
            assert list(forced) == emitted[: len(forced)]
            for ids, (logits, ref) in zip(batches, refs, strict=True):
                out = step(ids, actual)
                actual = out.past_key_values
                assert torch.equal(out.logits[:, -1], logits) and compare_cache(
                    actual, ref
                ), arm
            return {"steps": n}

        with patch.object(module, "greedy_decode", trace):
            if module is handoff:
                handoff.continuation(model, tok, row, arm)
            elif module is memory:
                memory.intervene(
                    model,
                    tok,
                    row,
                    arm,
                    {"span_token_ids": emitted[4:6], "eos": False, "steps": n},
                )
            else:
                r = online.online(
                    model, tok, row, arm, {"width": 2, "position": 7}, set(equals)
                )
                assert r["trigger"] == min(native) and r["native_steps"] == len(native)
        checked[arm] = {
            "steps_checked": n,
            "native_steps": sorted(native),
            "cache_and_logits_exact": True,
        }
    save(
        RUN / f"reasoning-switch-audit-{site}.json",
        {"gpu": torch.cuda.get_device_name(), "cases": checked},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site", choices=("local", "diamond", "x570"))
    run(parser.parse_args().site)
