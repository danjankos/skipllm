"""Compare three requested cash amounts with three phrasings of net outlay at fixed Writer depth."""

import argparse
import random

from writer_followup import read
from writer_label_replication import weights
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_scope_training import ROOT as PRIOR
from writer_scope_training import draw, site
from writer_task_policy import freeze, sha

ROOT = PRIOR / "amount-targets"
DESIGN = ROOT / "design.json"
PLAN = ROOT / "train-plan.json"
TASKS = ("gross", "proceeds", "net")
ORDERS = ("a", "b")
REGIMES = ("net", "three")
LEARNED = tuple(f"{regime}-{order}" for order in ORDERS for regime in REGIMES)
ARMS = ("W0", "verified", *LEARNED)
PANELS = ("transactions", "stories", "svamp", "gsm")
TRAIN = (
    ("Pia", "shops", "cases", "globes"),
    ("Yan", "farms", "boxes", "rakes"),
    ("Kim", "clinics", "trays", "bottles"),
    ("Teo", "schools", "packs", "brushes"),
    ("Yuri", "theaters", "bins", "lamps"),
    ("Ada", "libraries", "cartons", "maps"),
    ("Leon", "studios", "parcels", "mugs"),
    ("Mei", "offices", "bundles", "folders"),
)
TEST = (
    ("Rosa", "clubs", "cases", "medals"),
    ("Malik", "crews", "pallets", "tiles"),
    ("Amir", "stations", "crates", "radios"),
    ("Nina", "gardens", "sacks", "bulbs"),
    ("Luz", "kiosks", "trays", "cups"),
    ("Bo", "teams", "packs", "caps"),
    ("Eva", "museums", "boxes", "posters"),
    ("Ari", "hotels", "cartons", "towels"),
)


def problem(words, numbers, n_marked, role, form, evaluation):
    name, groups, containers, items = words
    g, c, u, p, s = numbers
    if evaluation:
        opening = f"{name} paid for an order of {items} for {g} {groups}. The order set aside {c} {containers} for each of them, with {u} {items} in a {containers[:-2] if containers == 'boxes' else containers[:-1]}. Every item on the invoice cost ${p}."
        marked = (
            "one of the allocations"
            if n_marked == 1
            else f"{n_marked} of the allocations"
        )
        opening += f" On the delivery list, {marked} had a star."
        sale = (
            (
                "A second customer bought only the starred stock.",
                "A second customer bought everything except the starred stock.",
            ),
            (
                "The unstarred stock stayed in storage. All the remaining stock was resold.",
                "The starred stock stayed in storage. All the remaining stock was resold.",
            ),
            (
                "Everything with a star changed hands; the seller retained everything else.",
                "Everything without a star changed hands; the seller retained everything else.",
            ),
            (
                "A buyer received all the items in the starred allocations and nothing more.",
                "A buyer received all the items in the unstarred allocations and nothing more.",
            ),
        )[form][role == "other"]
        questions = {
            "gross": (
                "What was the dollar amount on the original purchase invoice?",
                "How many dollars did the entire shipment cost before anything was resold?",
            )[form % 2],
            "proceeds": (
                "How many dollars came in from the second customer?",
                "How much revenue in dollars did the resale bring in?",
            )[form % 2],
            "net": (
                "How many dollars of the original payment were still out of pocket after the resale?",
                "How many dollars did the whole order cost after subtracting the resale revenue?",
            )[form % 2],
        }
        stem = f"{opening} {sale} Each item resold fetched ${s}."
    else:
        opening = f"{name} ordered {items} for {g} {groups}. Each received an allocation of {c} {containers} holding {u} {items} each. The purchase price was ${p} per item."
        sale = (
            (
                "One allocation was marked. Only its contents were sold.",
                "One allocation was marked. The contents of every other allocation were sold.",
            ),
            (
                "One allocation was canceled. Its goods alone went to a resale buyer.",
                "One allocation was canceled. Its goods stayed; a buyer took all the other allocations.",
            ),
            (
                "One allocation was chosen for resale, with all other goods kept.",
                "One allocation was kept, with all other goods sent to resale.",
            ),
            (
                "All goods belonging to a single allocation went to another buyer.",
                "All goods apart from those belonging to a single allocation went to another buyer.",
            ),
        )[form][role == "other"]
        stem = f"{opening} {sale} The resale price was ${s} per item."
        questions = {
            "gross": "How many dollars were paid to purchase the whole original order?",
            "proceeds": "How many dollars did the seller receive from this resale?",
            "net": "What was the net expenditure in dollars after this resale?",
            "net0": "How many dollars did the entire purchase cost after crediting the resale?",
            "net1": "How much in dollars did the seller spend in total minus the money recovered?",
        }
    h = n_marked if role == "marked" else g - n_marked
    each = c * u
    sold = h * each
    total = g * each
    gross = total * p
    proceeds = sold * s
    amounts = {"gross": gross, "proceeds": proceeds, "net": gross - proceeds}
    derivation = f"Each allocation contains {c} x {u} = {each} items.\nThe purchase covers {g} allocations: {g} x {each} = {total} items. Purchase cost = {total} x {p} = {gross} dollars.\nThe resale covers {h} allocations: {h} x {each} = {sold} items. Resale revenue = {sold} x {s} = {proceeds} dollars.\nNet expenditure = {gross} - {proceeds} = {gross - proceeds} dollars.\n"
    return stem, questions, amounts, derivation


def training_example(tok, question, derivation, answer):
    prompt = chat_ids(tok, question)
    rationale = tok.encode(derivation, add_special_tokens=False)
    final = tok.encode("#### " + str(answer), add_special_tokens=False) + [
        tok.eos_token_id
    ]
    assert tok.decode(rationale + final[:-1]) == derivation + "#### " + str(answer)
    n = 32 - len(final)
    first = len(prompt) - 1
    positions = [first + j * (len(rationale) - 1) // (n - 1) for j in range(n)] + list(
        range(first + len(rationale), first + len(rationale) + len(final))
    )
    assert n >= 2 and len(set(positions)) == 32
    return {
        "ids": prompt + rationale + final,
        "first": first,
        "positions": positions,
        "answer": answer,
        "final_len": len(final),
    }


def prepare():
    import ast
    from collections import defaultdict
    from fractions import Fraction

    from transformers import AutoTokenizer

    from writer_action_study import OLD
    from writer_protection_transfer import SOURCE, SPEC, number, template
    from writer_target_quantity import DESIGN as TRANS

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rng = random.Random(27113021)
    prior = read(PRIOR / "design.json")
    tx = read(TRANS)
    seen = {tuple(v["numbers"]) for v in prior["cases"].values()}
    seen.update(
        (v["groups"], v["per_group"], v["units"], v["price"], v["sale"])
        for v in tx["transactions"].values()
        if v["panel"] == "transfer"
    )
    cases = {}
    questions = []
    train = []
    gold = {k: {} for k in PANELS}
    for split, domains, size in (("train", TRAIN, 64), ("dev", TEST, 48)):
        for i in range(size):
            multi = split == "dev" and (i // 8 + i % 8) % 2 == 1
            marked = 2 + i // 16 % 2 if multi else 1
            while True:
                nums = draw(rng, seen)
                g, _c, _u, p, s = nums
                if g - marked < (2 if multi else 1) or marked == g - marked:
                    continue
                if all(g * p != 2 * h * s for h in (marked, g - marked)):
                    break
            cid = split + str(i)
            form = (i // 8 + i % 8) % 4
            # Rotate the two scope difficulties across every domain and each wording.
            if split == "dev":
                form = (i // 8 + (i % 8) // 2) % 4
            cases[cid] = {
                "numbers": list(nums),
                "marked": marked,
                "domain": i % 8,
                "form": form,
                "multi": multi,
            }
            for role in ("marked", "other"):
                stem, qs, amounts, deriv = problem(
                    domains[i % 8], nums, marked, role, form, split == "dev"
                )
                for j, task in enumerate(TASKS):
                    if split == "train":
                        examples = {}
                        for regime in REGIMES:
                            ask = (
                                task
                                if regime == "three" or task == "net"
                                else f"net{j}"
                            )
                            val = amounts[task if regime == "three" else "net"]
                            examples[regime] = training_example(
                                tok, stem + " " + qs[ask], deriv, val
                            )
                        train.append(
                            {"case": cid, "role": role, "slot": task, **examples}
                        )
                    else:
                        key = cid + "-" + role + "-" + task
                        q = stem + " " + qs[task]
                        questions.append(
                            {
                                "id": key,
                                "case": cid,
                                "role": role,
                                "task": task,
                                "question": q,
                                "ids": chat_ids(tok, q),
                                "site": site(i),
                            }
                        )
                        gold["transactions"][key] = str(amounts[task])
    archive = read(OLD / "train.json")
    c4 = [j for j, r in enumerate(archive) if r["kind"] == "c4"]
    math = [j for j, r in enumerate(archive) if r["kind"] != "c4"]
    orders = {}
    for order, seed in (("a", 27113022), ("b", 27113023)):
        sh = random.Random(seed)
        orders[order] = []
        for e in range(2):
            steps = [["target", j] for j in range(len(train))] + [
                ["rehearsal", j]
                for j in c4[96 * e : 96 * (e + 1)] + math[96 * e : 96 * (e + 1)]
            ]
            sh.shuffle(steps)
            orders[order].extend(steps)
    stories = [
        q
        for q in tx["rows"]
        if q["id"].startswith("transfer-") and q["target"] in TASKS
    ]
    for q in stories:
        val = tx["transactions"][q["transaction"]][q["target"]]
        gold["stories"][q["id"]] = str(val if isinstance(val, int) else val[0])
    data = read(SOURCE)
    prev = read(SPEC)
    assert sha(SOURCE) == prev["source_sha256"] == prior["source_svamp"]
    used = {q["id"] for q in prev["questions"] + prior["panels"]["svamp"]}
    excluded = {template(r["Body"]) for r in data if r["ID"] in used}
    candidates = defaultdict(list)
    for r in data:
        k = template(r["Body"])
        if k not in excluded and number(
            ast.parse(r["Equation"].strip(), mode="eval").body
        ) == Fraction(str(r["Answer"])):
            candidates[k].append(r)
    svamp = []
    for j, k in enumerate(rng.sample(sorted(candidates), 192)):
        r = rng.choice(candidates[k])
        i = r["ID"]
        q = r["Body"].strip() + " " + r["Question"].strip()
        svamp.append({"id": i, "question": q, "ids": chat_ids(tok, q), "site": site(j)})
        gold["svamp"][i] = str(Fraction(str(r["Answer"])))
    gold["gsm"] = read(PRIOR / "gold.json")["gsm-repeat"]
    freeze(ROOT / "gold.json", gold)
    freeze(
        PLAN,
        {"rows": train, "orders": orders, "archive_sha256": sha(OLD / "train.json")},
    )
    freeze(
        DESIGN,
        {
            "cases": cases,
            "panels": {
                "transactions": questions,
                "stories": stories,
                "svamp": svamp,
                "gsm": prior["panels"]["gsm-repeat"],
            },
            "plan_sha256": sha(PLAN),
            "gold_sha256": sha(ROOT / "gold.json"),
            "parent_report": sha(PRIOR / "count-hints/report.json"),
            "scope_design": sha(PRIOR / "design.json"),
            "source_sha256": sha(SOURCE),
            "svamp_unused_families": len(candidates),
            "svamp_excluded": len(excluded),
            "warm": prior["warm"],
            "protocol": "Full W8 24; tune the 21-23 Writers. Same 64 inventories, two opposing sale scopes, 3 question slots, worked calculations and initial checkpoint. Net-only asks 3 distinct net phrasings; three-target asks for gross, resale, net independently. Two epochs, identical 384 rehearsal steps total and two fixed orders; per target allocate 32 CE positions including every final-answer token, and use 32 warm KL anchors per step. AdamW peak 1e-5, target CE weight 0.5. Differences in prompt and final numerical answer lengths are recorded. Greedy 2048, no hints, no official test. Monitoring the gold inputs to scoring only.",
            "primary": "Compare three vs net on fraction of scope variants with all three independently generated final amounts correct; average the two variants and two locked training orders within each of the 48 dev transactions before resampling transactions. Require a positive paired 95% interval and compare vs warm separately. Report all-six, both net, component accuracy, arithmetic consistency irrespective of gold, one/multiple marked groups, earlier stories, old 128 GSM and 192 unused SVAMP families. For general arithmetic report paired 95% CI vs warm and descriptive -3pp margin; no checkpoint selection.",
        },
    )


def train(arm):
    from writer_action_study import OLD
    from writer_fork_train import train_sequence

    cfg = read(DESIGN)
    p = read(PLAN)
    archive = read(OLD / "train.json")
    regime, order = arm.split("-")
    assert (
        sha(PLAN) == cfg["plan_sha256"]
        and sha(OLD / "train.json") == p["archive_sha256"]
    )

    def sample(i):
        typ, j = i
        if typ == "target":
            r = p["rows"][j][regime]
            return r["ids"], r["first"], None, False
        r = archive[j]
        return r["ids"], r["positions"][0], None, False

    def positions(i):
        return p["rows"][i[1]][regime]["positions"] if i[0] == "target" else []

    w, n = weights("verified")
    train_sequence(
        arm,
        ROOT,
        DESIGN,
        PLAN,
        cfg["warm"],
        p["orders"][order],
        sample,
        1e-5,
        0,
        32,
        1152,
        0,
        warm_arm=n,
        warm_folder=w,
        answer_positions=positions,
        answer_weight=0.5,
    )


def source(a):
    return None if a == "W0" else weights(a) if a == "verified" else (ROOT, a)


def worker(site_name, mode, slot):
    cfg = read(DESIGN)
    arms = ARMS[:2] if mode == "base" else LEARNED
    j = slot % len(arms)
    for a in arms[j:] + arms[:j]:
        generate_arm(
            site_name,
            a,
            PANELS if slot % 2 else PANELS[::-1],
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=cfg["panels"].__getitem__,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train", "local", "diamond", "x570"))
    p.add_argument("mode", nargs="?")
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "train" and a.mode in LEARNED:
        train(a.mode)
    elif a.action in ("local", "diamond", "x570") and a.mode in ("base", "learned"):
        worker(a.action, a.mode, a.slot)
    else:
        p.error("invalid operation or arm")
