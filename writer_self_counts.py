"""Use two model-generated item counts to answer a net-outlay question without gold inputs."""

import argparse
from fractions import Fraction

from answer_recovery import answer_key, extract
from writer_action_study import claim
from writer_followup import generate, read, save
from writer_kv23 import W8
from writer_placement import chat_ids, load
from writer_quantity_ledger import ARMS, weight_source
from writer_quantity_ledger import ROOT as LEDGER
from writer_target_quantity import DESIGN as PROBE
from writer_task_policy import freeze, install, sha

ROOT = LEDGER / "self-counts"
DESIGN = ROOT / "design.json"
STEPS = ("bought", "sold", "net")
NOUNS = ("masks", "books", "shirts", "bulbs", "tickets", "cans")


def prepare():
    old = read(PROBE)
    cases = []
    for q in old["rows"]:
        k = q["transaction"]
        f = old["transactions"][k]
        if f["panel"] != "transfer" or q["target"] != "net":
            continue
        noun = NOUNS[f["theme"]]
        cases.append(
            {
                "id": k,
                "stem": f["stem"],
                "site": q["site"],
                "original": q["question"],
                "sale_first": bool(int(k.split("-")[-1]) // 2),
                "bought": f"{f['stem']} How many {noun} were bought altogether in the original purchase, before any were sold?",
                "sold": f"{f['stem']} How many {noun} were sold in the later sale?",
            }
        )
    assert len(cases) == 24
    freeze(
        DESIGN,
        {
            "ledger_report": sha(LEDGER / "report.json"),
            "cases": cases,
            "arms": list(ARMS),
            "runtime": "Two fresh greedy chats asking for number of units bought and resold. Use only deterministic numeric extraction on each model's own generated text. Accept nonnegative integer counts. If both parse, insert exactly the existing inventory sentence with the two predicted numbers into the original net question; otherwise ask the original net question. Generate the final answer fresh even for identical prompts, same model and device, 2048 tokens per chat. Never show any gold value or supply human readings at inference.",
            "analysis": "Paired final net-answer gains and losses vs the original single call, vs neutral reminder, and vs oracle counts on 24 existing transactions. Also measure count correctness, parse fallback, complete output replay when inputs match, and actual generated tokens. Primary checkpoint is verified W8; others are historical and training-order controls. No adaptation or checkpoint selection.",
        },
    )


def integer(r):
    parsed = extract(r)
    value = parsed and parsed["answer"]
    if value is None:
        return None
    n = Fraction(value)
    return int(n) if n >= 0 and n.denominator == 1 else None


def net_question(case, bought, sold):
    if bought is None or sold is None:
        return case["original"]
    parts = (
        f"{bought} items were bought in the original purchase",
        f"{sold} items were sold in the later sale",
    )
    line = (
        " The transaction record confirms that "
        + " and that ".join(parts[::-1] if case["sale_first"] else parts)
        + "."
    )
    return case["stem"] + line + case["original"][len(case["stem"]) :]


def worker(site, slot):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    n = slot % len(ARMS)
    for a in ARMS[n:] + ARMS[:n]:
        folder = ROOT / "raw" / a
        cases = [
            c
            for c in cfg["cases"]
            if c["site"] == site and not (folder / (c["id"] + "-net.json")).exists()
        ]
        if not cases:
            continue
        model, tok = load()
        source = weight_source(a)
        digest = install(model, source[1], source[0]) if source is not None else None
        for c in cases:
            with claim(folder / (c["id"] + "-net.json")) as own:
                if not own:
                    continue
                counts = {}
                for step in STEPS:
                    i = c["id"] + "-" + step
                    path = folder / (i + ".json")
                    question = (
                        net_question(c, counts["bought"], counts["sold"])
                        if step == "net"
                        else c[step]
                    )
                    if not path.exists():
                        raw = generate(
                            model,
                            tok,
                            {"id": i, "ids": chat_ids(tok, question)},
                            "W0" if a == "W0" else "W8",
                            max_new_tokens=2048,
                        )
                        save(
                            path,
                            {
                                **raw,
                                "site": site,
                                "arm": a,
                                "design_sha256": tag,
                                "checkpoint_sha256": digest,
                                "question": question,
                                "predicted_counts": dict(counts)
                                if step == "net"
                                else None,
                            },
                        )
                    if step != "net":
                        counts[step] = integer(read(path))
        del model, tok


def samples(partial=False):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    for a in ARMS:
        src = weight_source(a)
        digest = (
            None
            if src is None
            else read(src[0] / (src[1] + "-train.json"))["checkpoint_sha256"]
        )
        for c in cfg["cases"]:
            counts = {}
            for step in STEPS:
                i = c["id"] + "-" + step
                p = ROOT / "raw" / a / (i + ".json")
                if not p.exists() and partial:
                    break
                r = read(p)
                assert (
                    r["arm"],
                    r["id"],
                    r["depth"],
                    tuple(r["sources"]),
                    r["site"],
                    r["checkpoint_sha256"],
                    r["design_sha256"],
                ) == (a, i, 24, () if a == "W0" else W8, c["site"], digest, tag)
                assert (
                    {"local": "4090", "diamond": "MI250", "x570": "9700"}[c["site"]]
                    in r["gpu"]
                    and 0 < r["steps"] <= 2048
                    and (r["eos"] or r["steps"] == 2048)
                )
                question = (
                    net_question(c, counts["bought"], counts["sold"])
                    if step == "net"
                    else c[step]
                )
                assert r["question"] == question
                if step == "net":
                    assert r["predicted_counts"] == counts
                else:
                    counts[step] = integer(r)
                yield (
                    {
                        "id": i,
                        "question": question,
                        "transaction": c["id"],
                        "step": step,
                    },
                    r,
                    answer_key("tqself-" + i, r["text"]),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570", "score"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "score":
        from writer_self_counts_score import score

        if not score():
            raise SystemExit("Waiting for generation or blind readings")
    else:
        worker(args.action, args.slot)
