"""Paired gross and net cash-outlay questions for full-depth writer checkpoints."""

import argparse
import random

from transformers import AutoTokenizer

from writer_followup import read
from writer_label_replication import BASES, LABELS, weights
from writer_label_replication import ROOT as PREVIOUS
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_task_policy import freeze, sha

ROOT = PREVIOUS / "target-quantity"
DESIGN = ROOT / "design.json"
ARMS = (*BASES, *LABELS)
ASK = ("gross", "net", "proceeds", "open")


def story(theme, groups, per_group, units, price, sale):
    return (
        f"Iris buys props for {groups} productions. Each production has {per_group} scenes and needs {units} masks per scene. She pays ${price} per mask. One production is canceled. She sells all its masks for ${sale} per mask.",
        f"A bookseller stocks {groups} booths with {per_group} boxes of {units} books apiece for each booth. Each book costs the bookseller ${price}. One booth closes. Another merchant buys every book from that booth for ${sale} each.",
        f"A running club buys supplies for {groups} teams. Each team has {per_group} runners, and each runner is allotted {units} shirts. The club pays ${price} per shirt. One team withdraws. The club sells that team's shirts for ${sale} each.",
        f"Leila pays ${price} for each of the bulbs she orders. The order covers {groups} gardens, each with {per_group} beds of {units} bulbs. One garden project is canceled. Leila sells the bulbs intended for that garden at ${sale} per bulb.",
        f"A theater company buys ${price} tickets for {groups} visiting groups. Each group contains {per_group} families of {units} people each, with one ticket per person. One group stays home. The company resells every ticket for that group at ${sale} apiece.",
        f"Ben orders paint for {groups} jobs. Each job uses {per_group} crates, each holding {units} cans. The supplier charges ${price} per can. One job is canceled and Ben sells the cans allocated to that job for ${sale} each.",
    )[theme]


SUBJECTS = ("Iris", "the bookseller", "the club", "Leila", "the theater company", "Ben")


def questions(subject, wording):
    if wording == 0:
        return {
            "gross": f"How many dollars did {subject} pay for the original purchase, before the sale?",
            "net": f"After counting the money from the sale, what was the net cost in dollars to {subject}?",
            "proceeds": f"How many dollars did {subject} receive from the sale?",
            "open": f"How much money did {subject} spend?",
        }
    return {
        "gross": f"What was the dollar amount on the supplier's invoice to {subject} for the entire order?",
        "net": f"By how many dollars was {subject}'s cash balance lower after both transactions than before either one?",
        "proceeds": f"What dollar amount did the second buyer hand over to {subject}?",
        "open": f"What did {subject} spend in dollars?",
    }


def prepare():
    src = next(
        q for q in read(PREVIOUS / "design.json")["panels"]["eval"] if q["id"] == 3909
    )
    initial = src["question"]
    clause, query = initial.rsplit("  ", 1)
    assert query == "How much money did he spend?" and clause.endswith("for $4.")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rng = random.Random(27113001)
    rows = []
    transactions = {}

    def add(key, stem, endings, site, facts):
        transactions[key] = dict(stem=stem, site=site, **facts)
        for kind in ASK:
            sep = "  " if key.startswith("source-") else " "
            q = stem + sep + endings[kind]
            rows.append(
                {
                    "id": f"{key}-{kind}",
                    "transaction": key,
                    "target": kind,
                    "site": site,
                    "question": q,
                    "ids": chat_ids(tok, q),
                }
            )

    sites = ["local"] * 13 + ["diamond"] * 10 + ["x570"]
    rng.shuffle(sites)
    values = set()
    for theme, who in enumerate(SUBJECTS):
        for n in range(4):
            while True:
                groups, per_group, units = (
                    rng.randint(3, 7),
                    rng.randint(2, 8),
                    rng.randint(2, 6),
                )
                price = rng.randint(4, 15)
                sale = rng.randint(1, price - 1)
                gross, proceeds = (
                    groups * per_group * units * price,
                    per_group * units * sale,
                )
                if (
                    gross not in values
                    and gross - proceeds not in values
                    and len({gross, proceeds, gross - proceeds}) == 3
                ):
                    break
            values.update((gross, gross - proceeds))
            wording = (n + theme) % 2
            add(
                f"transfer-{theme}-{n}",
                story(theme, groups, per_group, units, price, sale),
                questions(who, wording),
                sites[4 * theme + n],
                {
                    "panel": "transfer",
                    "theme": theme,
                    "wording": wording,
                    "groups": groups,
                    "per_group": per_group,
                    "units": units,
                    "price": price,
                    "sale": sale,
                    "gross": gross,
                    "proceeds": [proceeds],
                    "net": [gross - proceeds],
                },
            )
    endings = {
        "gross": "How much did he pay for the wigs before the sale?",
        "net": "After counting the money he got from the sale, what was his net cost for the wigs?",
        "proceeds": "How much money did he receive from selling the wigs?",
        "open": query,
    }
    for k, stem, receipts in (
        ("ambiguous", clause, [40, 4]),
        ("each", clause.removesuffix("for $4.") + "for $4 per wig.", [40]),
        (
            "lot",
            clause.removesuffix("for $4.") + "as a single lot for $4 in total.",
            [4],
        ),
    ):
        add(
            "source-" + k,
            stem,
            endings,
            src["site"],
            {
                "panel": "source",
                "gross": 150,
                "proceeds": receipts,
                "net": [150 - v for v in receipts],
            },
        )
    assert len(rows) == 108 and len({q["question"] for q in rows}) == 108
    exact = next(q for q in rows if q["id"] == "source-ambiguous-open")
    assert (exact["question"], exact["ids"]) == (src["question"], src["ids"])
    freeze(
        DESIGN,
        {
            "seed": 27113001,
            "previous_report": sha(PREVIOUS / "report.json"),
            "arms": list(ARMS),
            "rows": rows,
            "transactions": transactions,
            "primary": "For each model, count the 24 transfer transactions for which BOTH independently generated answers, to the explicit purchase amount and net outlay questions, are correct. Compare all 18 checkpoints against warm W8 on the same transactions, report each training order, and native as a reference.",
            "diagnostics": "Record sale proceeds, gross/net swaps and unresolved final answers. Open wording has no unique target and is classified by the amount selected. Report both wording families. Treat the 3 variants of the original stem separately; the unspecified resale price may mean each or the entire lot. On the exact original prompt compare all token hashes against the previous generation. No training, selection or official test. Counts are conditional on this constructed set.",
        },
    )


def worker(site, slot):
    cfg = read(DESIGN)
    tag = sha(DESIGN)
    n = slot % len(ARMS)
    for a in ARMS[n:] + ARMS[:n]:
        generate_arm(
            site,
            a,
            ("contrast",),
            ROOT,
            tag,
            weights(a),
            get_questions=lambda _: cfg["rows"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    p.add_argument("slot", type=int, nargs="?", default=0)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        worker(args.action, args.slot)
