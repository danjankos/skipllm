"""Train complete W8 writers to bind a sale to an identified inventory group."""

import argparse
import random

from writer_followup import read
from writer_kv23 import RUN
from writer_label_replication import weights
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = RUN / "scope-training"
DESIGN = ROOT / "design.json"
PLAN = ROOT / "train-plan.json"
PANELS = ("binding", "svamp", "gsm-repeat", "earlier")
ORDERS = ("a", "b")
LOSSES = ("solution", "bought", "sold")
LEARNED = tuple(f"{loss}-{order}" for order in ORDERS for loss in LOSSES)
ARMS = ("W0", "verified", *LEARNED)
TRAIN_DOMAINS = (
    ("depot", "depots", "cartons", "lamps"),
    ("camp", "camps", "cases", "mugs"),
    ("site", "sites", "bundles", "brushes"),
    ("venue", "venues", "boxes", "badges"),
    ("school", "schools", "packs", "rulers"),
    ("studio", "studios", "trays", "jars"),
)
TEST_DOMAINS = (
    ("branch", "branches", "parcels", "radios"),
    ("kiosk", "kiosks", "crates", "melons"),
    ("warehouse", "warehouses", "pallets", "stools"),
    ("office", "offices", "boxes", "folders"),
    ("outlet", "outlets", "cases", "bottles"),
    ("workshop", "workshops", "bins", "gears"),
)


def site(index):
    slot = index * 13 % 32
    return "local" if slot < 16 else "diamond" if slot < 31 else "x570"


def draw(rng, seen):
    while True:
        groups = rng.randint(3, 8)
        stacks = rng.randint(2, 8)
        units = rng.randint(2, 7)
        price = rng.randint(4, 15)
        sale = rng.randint(1, price - 1)
        item = (groups, stacks, units, price, sale)
        if item not in seen:
            seen.add(item)
            return item


def make_case(domain, item, form, evaluation):
    group, plural, boxes, noun = domain
    groups, stacks, units, price, sale = item
    body = f"A dealer bought {noun} for {groups} {plural}. Each {group} was assigned {stacks} {boxes} of {units} {noun} each. The dealer paid ${price} for every {noun[:-1] if noun != 'brushes' else 'brush'} in the entire order."
    if evaluation:
        mark = f" One {group} was highlighted on the dispatch sheet."
        variants = (
            (
                f"Only the shipment for the highlighted {group} went to the second buyer.",
                f"Every shipment except the one for the highlighted {group} went to the second buyer.",
            ),
            (
                f"The dealer kept the stock for every unhighlighted {group} and sold what was left.",
                f"The dealer kept the highlighted {group}'s stock and sold what was left.",
            ),
            (
                f"The highlighted {group} supplied the buyer, and all other {plural} kept their stock.",
                f"The highlighted {group} kept its stock, and all other {plural} supplied the buyer.",
            ),
            (
                f"The sale included the highlighted {group}'s allocation alone.",
                f"The sale excluded the highlighted {group}'s allocation and included everything else.",
            ),
        )
        ending = (
            "How many dollars of the dealer's original outlay remained after crediting the sale?",
            "After both transactions, by how many dollars had the dealer's cash decreased?",
        )[form % 2]
    else:
        mark = f" Exactly one {group} was marked with a red label."
        variants = (
            (
                f"The dealer sold the goods assigned to the marked {group} only.",
                f"The dealer sold the goods assigned to the unmarked {plural} only.",
            ),
            (
                f"The dealer kept the goods for the other {plural} and sold the marked allocation.",
                f"The dealer kept the marked allocation and sold the goods for the other {plural}.",
            ),
            (
                "A resale buyer took the marked allocation and nothing else.",
                "A resale buyer took everything apart from the marked allocation.",
            ),
            (
                f"The goods in the sale belonged to the marked {group}. All other goods stayed with the dealer.",
                f"The goods in the sale belonged to all the other {plural}. The marked goods stayed with the dealer.",
            ),
        )
        ending = (
            "What was the net cost to the dealer after this sale?",
            "How much was the total purchase cost minus the resale proceeds?",
        )[form % 2]
    pair = {}
    for idx, which in enumerate(("one", "rest")):
        h = 1 if idx == 0 else groups - 1
        bill = groups * stacks * units * price
        receipts = h * stacks * units * sale
        stem = (
            body
            + mark
            + " "
            + variants[form][idx]
            + f" The resale price was ${sale} per item."
        )
        pair[which] = {
            "net_question": stem + " " + ending,
            "count_question": stem + f" How many {noun} went to the resale buyer?",
            "bought_groups": groups,
            "sold_groups": h,
            "each": stacks * units,
            "bill": bill,
            "receipts": receipts,
            "net": bill - receipts,
            "sold_count": h * stacks * units,
        }
    return pair


def training_row(tok, r, case_id, role, price, sale):
    prompt = chat_ids(tok, r["net_question"])
    text = f"Groups purchased: {r['bought_groups']}. Groups sold: {r['sold_groups']}.\nItems per group: {r['each']}.\nPurchase = {r['bought_groups']} x {r['each']} x {price} = {r['bill']}.\nResale = {r['sold_groups']} x {r['each']} x {sale} = {r['receipts']}.\nNet cost = {r['bill']} - {r['receipts']} = {r['net']}.\n#### {r['net']}"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = prompt + enc["input_ids"] + [tok.eos_token_id]
    positions = {}
    for k, label in (("bought", "Groups purchased: "), ("sold", "Groups sold: ")):
        start = text.index(label) + len(label)
        j = next(
            j
            for j, span in enumerate(enc["offset_mapping"])
            if tuple(span) == (start, start + 1)
        )
        positions[k] = len(prompt) + j - 1
        assert tok.decode([ids[positions[k] + 1]]) == str(r[k + "_groups"])
    common = [
        j for j in range(len(prompt) - 1, len(ids) - 1) if j not in positions.values()
    ]
    return {
        "case": case_id,
        "role": role,
        "ids": ids,
        "first": len(prompt) - 1,
        "positions": positions,
        "common": common,
    }


def prepare():
    import ast
    from collections import defaultdict
    from fractions import Fraction

    from transformers import AutoTokenizer

    from writer_action_study import OLD
    from writer_label_replication import DESIGN as PRIOR
    from writer_protection_transfer import SOURCE, SPEC, number, template
    from writer_self_counts import ROOT as SELF
    from writer_target_quantity import DESIGN as TRANSACTIONS

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rng = random.Random(27113011)
    seen = set()
    previous = read(TRANSACTIONS)
    for f in previous["transactions"].values():
        if f["panel"] == "transfer":
            seen.add((f["groups"], f["per_group"], f["units"], f["price"], f["sale"]))
    train = []
    cases = {}
    binding = []
    gold = {p: {} for p in PANELS}
    for evaluation, domains, n_cases in (
        (False, TRAIN_DOMAINS, 96),
        (True, TEST_DOMAINS, 48),
    ):
        for n in range(n_cases):
            case_id = ("test" if evaluation else "train") + str(n)
            item = draw(rng, seen)
            domain = domains[n % len(domains)]
            form = (n // len(domains) + n % len(domains)) % 4
            pair = make_case(domain, item, form, evaluation)
            cases[case_id] = {"numbers": list(item), "domain": domain[0], "form": form}
            for which, r in pair.items():
                if evaluation:
                    for task in ("net", "count"):
                        i = f"{case_id}-{which}-{task}"
                        q = r[task + "_question"]
                        binding.append(
                            {
                                "id": i,
                                "question": q,
                                "ids": chat_ids(tok, q),
                                "case": case_id,
                                "which": which,
                                "task": task,
                                "site": site(n),
                            }
                        )
                        gold["binding"][i] = str(
                            r["net"] if task == "net" else r["sold_count"]
                        )
                else:
                    train.append(
                        training_row(tok, r, case_id, which, item[-2], item[-1])
                    )
    archive = read(OLD / "train.json")
    c4 = [i for i, r in enumerate(archive) if r["kind"] == "c4"]
    math = [i for i, r in enumerate(archive) if r["kind"] != "c4"]
    order = {}
    for label, seed in (("a", 27113012), ("b", 27113013)):
        shuffle = random.Random(seed)
        order[label] = []
        for epoch in range(2):
            rehearsal = (
                c4[96 * epoch : 96 * (epoch + 1)] + math[96 * epoch : 96 * (epoch + 1)]
            )
            steps = [["target", j] for j in range(len(train))] + [
                ["rehearsal", j] for j in rehearsal
            ]
            shuffle.shuffle(steps)
            order[label].extend(steps)
    prior = read(PRIOR)
    gsm = rng.sample(prior["panels"]["eval"], 128)
    prior_gold = read(PRIOR.parent / "eval-gold.json")
    gold["gsm-repeat"] = {str(q["id"]): prior_gold[str(q["id"])] for q in gsm}
    prev = read(SPEC)
    assert sha(SOURCE) == prev["source_sha256"]
    used = {q["id"] for q in prev["questions"]}
    data = read(SOURCE)
    old_templates = {template(r["Body"]) for r in data if r["ID"] in used}
    candidates = defaultdict(list)
    for r in data:
        key = template(r["Body"])
        if key not in old_templates and number(
            ast.parse(r["Equation"].strip(), mode="eval").body
        ) == Fraction(str(r["Answer"])):
            candidates[key].append(r)
    svamp = []
    for j, k in enumerate(rng.sample(sorted(candidates), 256)):
        r = rng.choice(candidates[k])
        q = r["Body"].strip() + " " + r["Question"].strip()
        i = r["ID"]
        svamp.append({"id": i, "ids": chat_ids(tok, q), "question": q, "site": site(j)})
        gold["svamp"][i] = str(Fraction(str(r["Answer"])))
    earlier = [
        q
        for q in previous["rows"]
        if q["id"].startswith("transfer-") and q["target"] == "net"
    ]
    gold["earlier"] = {
        q["id"]: str(previous["transactions"][q["transaction"]]["net"][0])
        for q in earlier
    }
    warm_folder, name = weights("verified")
    freeze(ROOT / "gold.json", gold)
    freeze(
        PLAN,
        {"rows": train, "orders": order, "archive_sha256": sha(OLD / "train.json")},
    )
    freeze(
        DESIGN,
        {
            "parent_report": sha(SELF / "report.json"),
            "warm": sha(warm_folder / (name + ".safetensors")),
            "source_svamp": sha(SOURCE),
            "excluded_svamp_families": len(old_templates),
            "svamp_candidate_families": len(candidates),
            "panels": {
                "binding": binding,
                "svamp": svamp,
                "gsm-repeat": gsm,
                "earlier": earlier,
            },
            "cases": cases,
            "gold_sha256": sha(ROOT / "gold.json"),
            "plan_sha256": sha(PLAN),
            "lr": 1e-5,
            "common_ce": 0.5,
            "auxiliary_ce": 0.5,
            "protocol": "Full 24-layer W8 warm start. Update only original Writer projections at 21-23. All six checkpoints see the identical 192 counterfactual solutions per epoch and the same mathematical/C4 rehearsal samples; two predeclared shuffled orders. All target solution tokens except the two declaration digits are supervised in each arm. Compare extra CE on sold group count versus bought group count, and a common-only baseline. Both digits are one token. Two epochs, 32 warm KL anchors per step. Greedy no-hint evaluation, up to 2048 new tokens. No selection or official test.",
            "primary": "Compare sold versus bought auxiliary loss on the rate of both net-outlay questions correct per unseen inventory transaction (averaged over two fixed orders). Report paired case bootstrap interval conditional on the 48 cases and fixed templates, ordering and controls. Secondary: effect of solution training against warm; both sold-count answers; 256 previously unused SVAMP body families, one item per family; 128 previously used GSM8K questions; earlier 24 transaction net answers. Assess SVAMP retention with paired 95% intervals for mean accuracy difference vs warm and a stated 3-percentage-point tolerance; descriptive across multiple arms, no policy selection.",
        },
    )


def train(a):
    from writer_action_study import OLD
    from writer_fork_train import train_sequence

    cfg = read(DESIGN)
    plan = read(PLAN)
    archive = read(OLD / "train.json")
    assert (
        sha(PLAN) == cfg["plan_sha256"]
        and sha(OLD / "train.json") == plan["archive_sha256"]
    )
    loss, order = a.split("-")
    warm, name = weights("verified")

    def sample(i):
        typ, j = i
        if typ == "rehearsal":
            r = archive[j]
            return r["ids"], r["positions"][0], None, False
        r = plan["rows"][j]
        return (
            r["ids"],
            r["first"],
            r["positions"]["sold" if loss == "sold" else "bought"],
            loss != "solution",
        )

    def shared(i):
        typ, j = i
        return plan["rows"][j]["common"] if typ == "target" else []

    train_sequence(
        a,
        ROOT,
        DESIGN,
        PLAN,
        cfg["warm"],
        plan["orders"][order],
        sample,
        cfg["lr"],
        cfg["auxiliary_ce"],
        32,
        768,
        0 if loss == "solution" else 384,
        warm_arm=name,
        warm_folder=warm,
        answer_positions=shared,
        answer_weight=cfg["common_ce"],
    )


def source(a):
    return None if a == "W0" else weights("verified") if a == "verified" else (ROOT, a)


def worker(site_name, slot, phase):
    cfg = read(DESIGN)
    arms = ("W0", "verified") if phase == "base" else LEARNED
    tag = sha(DESIGN)
    j = slot % len(arms)
    for a in arms[j:] + arms[:j]:
        generate_arm(
            site_name,
            a,
            PANELS if slot % 2 else PANELS[::-1],
            ROOT,
            tag,
            source(a),
            get_questions=cfg["panels"].__getitem__,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train", "local", "diamond", "x570"))
    p.add_argument("mode", nargs="?")
    p.add_argument("slot", type=int, nargs="?", default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "train" and args.mode in LEARNED:
        train(args.mode)
    elif args.action in ("local", "diamond", "x570") and args.mode in (
        "base",
        "learned",
    ):
        worker(args.action, args.slot, args.mode)
    else:
        p.error("invalid action or model")
