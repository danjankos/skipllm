"""Change the W0/W8 writer route once at the prompt-to-decode boundary."""

from contextlib import ExitStack

import torch

from writer_bridge import compare_cache
from writer_followup import greedy_decode, route
from writer_kv23 import W8
from writer_placement import data
from writer_trial import conditional

ROUTES = {
    "native-prompt": ((), W8),
    "native-decode": (W8, ()),
}


def phase_step(model, prefill_sources, decode_sources, stack):
    decode_entered = False

    def step(ids, cache):
        nonlocal decode_entered
        if cache is None:
            with route(model, prefill_sources, 24):
                return conditional(model, ids)
        if not decode_entered:
            stack.enter_context(route(model, decode_sources, 24))
            decode_entered = True
        out = conditional(model, ids, cache)
        assert out.past_key_values is cache
        return out

    return step


@torch.inference_mode()
def audit(model, arm):
    ids = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    prefill, decode = ROUTES[arm]
    raw_cache = streamed_cache = None
    lengths = []
    with ExitStack() as stack:
        steps = phase_step(model, prefill, decode, stack)
        # Compute the independent reference first, outside the persistent decode context.
        expected = []
        for index, part in enumerate((ids[:, :40], ids[:, 40:41], ids[:, 41:42])):
            with route(model, decode if index else prefill, 24):
                ref = conditional(model, part, raw_cache)
            raw_cache = ref.past_key_values
            import copy

            expected.append((ref.logits.detach().clone(), copy.deepcopy(raw_cache)))
        base_prompt = None
        for (ref_logits, ref_cache), part in zip(
            expected, (ids[:, :40], ids[:, 40:41], ids[:, 41:42]), strict=True
        ):
            out = steps(part, streamed_cache)
            streamed_cache = out.past_key_values
            assert torch.equal(out.logits, ref_logits) and compare_cache(
                streamed_cache, ref_cache
            )
            if base_prompt is None:
                base_prompt = out.logits[:, -1].argmax(-1).item()
            lengths.append(part.shape[1])
    # The endpoint of each phase agrees with the same route run by itself.
    return {
        "cache_and_logits_exact": True,
        "lengths": lengths,
        "audit_prompt_next_token": base_prompt,
    }


def generate(model, tok, row, arm, *, max_new_tokens=1024):
    prefill, decode = ROUTES[arm]
    with ExitStack() as stack:
        result = greedy_decode(
            model,
            tok,
            row,
            phase_step(model, prefill, decode, stack),
            max_new_tokens=max_new_tokens,
        )
    return {
        **result,
        "mode": "phase",
        "sources": decode,
        "prefill_sources": prefill,
        "decode_sources": decode,
    }


@torch.inference_mode()
def prompt_choices(site, studies=()):
    """Identify matched questions whose first emitted token is unaffected by the prefill route."""
    from writer_followup import read, save
    from writer_kv23 import RUN
    from writer_placement import load

    model, _ = load()
    for study in studies or ("confirm",):
        if study == "confirm":
            panel = read(RUN / "design.json")["confirm"]
            output = RUN / f"phase-prefill-{site}.json"
        elif study in ("count-select", "count-phase"):
            panel = read(RUN / (study + "-design.json"))[study]
            output = RUN / f"{study}-prefill-{site}.json"
        else:
            raise ValueError(study)
        rows = []
        for q in panel:
            if q["site"] != site:
                continue
            ids = torch.tensor([q["ids"]], device=model.device)
            row = {"id": q["id"]}
            for name, sources in (("W0", ()), ("W8", W8)):
                with route(model, sources, 24):
                    row[name] = int(
                        conditional(model, ids).logits[:, -1].argmax(-1).item()
                    )
            rows.append(row)
        save(output, {"gpu": torch.cuda.get_device_name(), "rows": rows})


if __name__ == "__main__":
    import sys

    prompt_choices(sys.argv[1], sys.argv[2:])
