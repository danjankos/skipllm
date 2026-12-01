"""Hold solution trajectories fixed while supervising equation choice or arithmetic execution."""

import argparse
import random
import re

from writer_action_study import OLD
from writer_amount_training import DESIGN as AMOUNT_DESIGN
from writer_amount_training import ROOT as AMOUNT
from writer_followup import read
from writer_label_replication import weights
from writer_placement import MODEL, chat_ids
from writer_protection_seeds import generate_arm
from writer_protection_transfer import SOURCE, template
from writer_scenario_layout import DESIGN as GRID_DESIGN
from writer_scenario_layout import ROOT as GRID
from writer_scope_training import site
from writer_task_policy import freeze, sha

ROOT = GRID / "equation-training"
DESIGN = ROOT / "design.json"
PLAN = ROOT / "train-plan.json"
GOLD = ROOT / "gold.json"
KINDS = ("trade", "recover", "split")
FAMILIES = dict(zip(KINDS, (17, 25, 63), strict=True))
TRIGGERS = dict(zip(KINDS, ("f17-b0q0", "f25-b0q1", "f63-b0q1"), strict=True))
ALTERNATES = dict(zip(KINDS, ("f17-b0q1", "f25-b0q0", "f63-b0q0"), strict=True))
BASE = ("W0", "W2", "W8", "verified")
LEARNED = tuple(f"{r}-{o}" for o in ("a", "b") for r in ("select", "execute"))
BASE_PANELS = ("direct", "hints", "transfer")
TRAINED_PANELS = ("direct", "transfer", "grid", "gsm")


def terms(kind, values, alternate):
    a, b, c = values
    if kind == "trade":
        return (a, b, -c) if alternate else (b, -c)
    if kind == "recover":
        return (a, -b) if alternate else (c, a, -b)
    return (a, b) if alternate else (c, a, b)


def format_expression(numbers):
    return str(numbers[0]) + "".join(
        (" + " if n > 0 else " - ") + str(abs(n)) for n in numbers[1:]
    )


def draw(kind, i, rng, used):
    while True:
        if kind == "trade":
            v = (rng.randint(35, 220), rng.randint(120, 220), rng.randint(51, 109))
        elif kind == "recover":
            v = (rng.randint(43, 99), rng.randint(17, 67), rng.randint(41, 118))
        else:
            v = (rng.randint(35, 98), rng.randint(380, 649), rng.randint(330, 579))
        a, b, c = v
        if kind == "trade" and ((b % 10 < c % 10) != bool(i % 2)):
            continue
        if kind == "recover" and not (a > b and c > b):
            continue
        answers = [sum(terms(kind, v, alt)) for alt in (False, True)]
        if v not in used and len({*v, *answers}) == 5 and min(answers) > 0:
            used.add(v)
            return v


def word_problem(kind, numbers, alt, split, i, grid):
    a, b, c = numbers
    if split == "direct":
        q = grid[(ALTERNATES if alt else TRIGGERS)[kind]]["question"]
        slots = iter(numbers)
        assert len(re.findall(r"\d+", q)) == 3
        return re.sub(r"\d+", lambda _: str(next(slots)), q)
    if split == "transfer":
        if kind == "trade":
            body = f"A print shop had {a} posters in stock on Monday morning. During the day it received {b} posters and shipped {c}."
            ask = (
                "By how many did the number received exceed the number shipped?",
                "How many posters were in stock at closing?",
            )[alt]
        elif kind == "recover":
            body = f"A tool room sent {a} drills out for service, and {b} drills came back from service. Its count after these changes was {c} drills."
            ask = (
                "How many drills were in the room before either change?",
                "How many more drills went out than came back?",
            )[alt]
        else:
            body = f"At the end of a concert a cashier had {c} tickets left in a box. Earlier the cashier had removed {a} tickets for guests and {b} tickets for subscribers."
            ask = (
                "How many tickets were initially in the box?",
                "How many tickets did the cashier remove altogether?",
            )[alt]
    else:
        person = ("Jo", "Ana", "Lee", "Sam")[i % 4]
        item = ("folders", "mugs", "badges", "tiles")[i % 4]
        if kind == "trade":
            body = (
                f"{person} started with {a} {item}, purchased {b} more, and sold {c}."
            )
            ask = (
                "How many more were bought than sold?",
                f"How many {item} remained?",
            )[alt]
        elif kind == "recover":
            body = f"{person} took {a} {item} out of a cabinet and then put {b} new ones in. The cabinet ended up holding {c}."
            ask = (
                "How many did the cabinet hold at the beginning?",
                "By how many did the number removed exceed the number put in?",
            )[alt]
        else:
            body = f"{person} gave {a} {item} to one group and {b} to a second group. There were {c} left."
            ask = (
                f"How many {item} did {person} start with?",
                "How many went to the two groups combined?",
            )[alt]
    return body + " " + ask


def trajectory(tok, question, nums):
    expr = format_expression(nums)
    tens = sum((1 if n > 0 else -1) * (abs(n) // 10 * 10) for n in nums)
    units = sum((1 if n > 0 else -1) * (abs(n) % 10) for n in nums)
    answer = sum(nums)
    assert tens + units == answer
    lead = "Expression: "
    left = lead + expr
    middle = left + ".\nAfter combining all signed tens and hundreds, the subtotal is "
    m1 = middle + str(tens)
    after = m1 + ". The signed ones sum to "
    m2 = after + str(units)
    end = m2 + ". The two subtotals give "
    solved = end + str(answer)
    prefix = solved + ".\n"
    text = prefix + "#### " + str(answer)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    prompt = chat_ids(tok, question)
    first = len(prompt) - 1

    def positions(ranges):
        return [
            first + i
            for i, (a, b) in enumerate(enc.offset_mapping)
            if any(l <= a < b <= r for l, r in ranges)
        ]

    # Keep arithmetic tokens only, excluding separators and surrounding prose.
    choice = positions(
        [
            (len(lead) + m.start(), len(lead) + m.end())
            for m in re.finditer(r"\d+|[+-]", expr)
        ]
    )
    ops = positions(
        [
            (len(lead) + m.start(), len(lead) + m.end())
            for m in re.finditer(r"[+-]", expr)
        ]
    )
    executed = positions(
        [(len(middle), len(m1)), (len(after), len(m2)), (len(end), len(solved))]
    )
    n = min(len(choice), len(executed), 8)

    def spread(indices, count):
        if count == 1:
            return [indices[len(indices) // 2]]
        return [indices[j * (len(indices) - 1) // (count - 1)] for j in range(count)]

    choice = sorted(ops + spread([v for v in choice if v not in ops], n - len(ops)))
    executed = spread(executed, n)
    final = positions([(len(prefix), len(text))]) + [first + len(enc.input_ids)]
    assert set(choice).isdisjoint(executed) and not (
        set(choice + executed) & set(final)
    )
    assert len(set(choice)) == len(set(executed)) == n >= 4
    assert tok.decode(enc.input_ids) == text and nums[0] > 0
    return {
        "ids": prompt + enc.input_ids + [tok.eos_token_id],
        "first": first,
        "select": choice,
        "execute": executed,
        "final": final,
        "answer": answer,
        "text": text,
    }


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    grid_cfg = read(GRID_DESIGN)
    grid = {q["id"]: q for q in grid_cfg["panels"]["grid"]}
    archive = read(OLD / "train.json")
    c4 = [i for i, r in enumerate(archive) if r["kind"] == "c4"]
    math = [i for i, r in enumerate(archive) if r["kind"] != "c4"]
    published = read(SOURCE)
    used = set()
    for k in KINDS:
        pattern = grid_cfg["families"][FAMILIES[k]]["template"]
        for r in published:
            if template(r["Body"]) == pattern:
                used.add(tuple(map(int, re.findall(r"\d+", r["Body"]))))
    original = read(GRID / "gold.json")
    for k in KINDS:
        q = grid[TRIGGERS[k]]
        nums = tuple(map(int, re.findall(r"\d+", q["question"])))
        assert all(
            sum(terms(k, nums, alt))
            == int(original[(ALTERNATES if alt else TRIGGERS)[k]])
            for alt in (False, True)
        )
    rng = random.Random(27113050)
    panels = {p: [] for p in ("direct", "hints", "transfer", "grid", "gsm")}
    gold = {p: {} for p in panels}
    train = []
    for split, n in (("train", 48), ("direct", 24), ("transfer", 24)):
        for j in range(n):
            for h, kind in enumerate(KINDS):
                case = f"{split}-{kind}-{j:02}"
                nums = draw(kind, j, rng, used)
                for alt in (False, True):
                    signed = terms(kind, nums, alt)
                    expr = format_expression(signed)
                    text = word_problem(kind, nums, alt, split, j, grid)
                    if split == "train":
                        train.append(
                            {
                                "case": case,
                                "kind": kind,
                                "alternate": alt,
                                "numbers": list(nums),
                                "question": text,
                                **trajectory(tok, text, signed),
                            }
                        )
                        continue
                    key = case + ("-other" if alt else "-trigger")
                    prompts = [(split, "direct", text)]
                    if split == "direct" and not alt:
                        prompts.extend(
                            [
                                (
                                    "hints",
                                    "reminder",
                                    text
                                    + " Use the calculation required by the question.",
                                ),
                                (
                                    "hints",
                                    "equation",
                                    text + " Use this calculation: " + expr + ".",
                                ),
                                (
                                    "hints",
                                    "isolated",
                                    "What is the value of " + expr + "?",
                                ),
                            ]
                        )
                    for panel, form, q in prompts:
                        i = key + "-" + form
                        panels[panel].append(
                            {
                                "id": i,
                                "case": case,
                                "kind": kind,
                                "alternate": alt,
                                "numbers": list(nums),
                                "equation": expr,
                                "form": form,
                                "site": site(3 * j + h),
                                "question": q,
                                "ids": chat_ids(tok, q),
                            }
                        )
                        gold[panel][i] = str(sum(signed))
    clean = {f["family"] for f in grid_cfg["families"] if not f["flag"]}
    panels["grid"] = [q for q in grid.values() if q["family"] in clean]
    gold["grid"] = {q["id"]: original[q["id"]] for q in panels["grid"]}
    panels["gsm"] = read(AMOUNT_DESIGN)["panels"]["gsm"]
    gold["gsm"] = read(AMOUNT / "gold.json")["gsm"]
    orders = {}
    for order, seed in (("a", 27113051), ("b", 27113052)):
        sh = random.Random(seed)
        orders[order] = []
        for e in range(2):
            steps = [["target", j] for j in range(len(train))] + [
                ["archive", j]
                for j in c4[e * 72 : (e + 1) * 72] + math[e * 72 : (e + 1) * 72]
            ]
            sh.shuffle(steps)
            orders[order].extend(steps)
    assert all(len(o) == 864 for o in orders.values()) and [
        len(panels[p]) for p in panels
    ] == [144, 216, 144, 252, 128]
    freeze(
        PLAN,
        {"rows": train, "orders": orders, "archive_sha256": sha(OLD / "train.json")},
    )
    freeze(GOLD, gold)
    folder, n = weights("verified")
    freeze(
        DESIGN,
        {
            "panels": panels,
            "plan_sha256": sha(PLAN),
            "gold_sha256": sha(GOLD),
            "grid_design": sha(GRID_DESIGN),
            "grid_scores": sha(GRID / "scores.json"),
            "grid_report": sha(GRID / "report.json"),
            "amount_scores": sha(AMOUNT / "scores.json"),
            "amount_design": sha(AMOUNT_DESIGN),
            "svamp_sha256": sha(SOURCE),
            "warm": read(folder / (n + "-train.json"))["checkpoint_sha256"],
            "diagnostic": "Repeat the three previously identified failures with 24 new number triples per story. Reuse original words; alternate target on every body. For trigger target compare direct, generic reminder, provided correct unevaluated expression, and expression in isolation. Freeze 4 checkpoints including native, W2, W8, adapted W8. Compare direct adapted versus unadapted W8 and the effect of the expression vs reminder. Cakes are balanced for a required ones-column borrow.",
            "training": "Two updates to the identical warm W8 checkpoint compared in two orders. Both receive identical synthetic questions, worked solutions, final targets, optimizer, KL anchors and rehearsal. Only intermediate CE positions differ: numeric operands/operators of the selected expression versus numeric tokens in its signed tens/ones subtotals and recombined result. Equal intermediate token count per example. Each train family has two different questions per inventory. Same 19,005,440 Writer elements at 21-23, full 24 layers.",
            "primary": "Select minus execute on the fraction of unfamiliar-wording transfer stories with BOTH independently generated final answers correct, averaged over two training orders before paired stratified bootstrap of number triples within each of three prespecified templates. Conditional on these templates and orders. Report warm vs both, direct rewrites, all 63 previously clean SVAMP families (paired four-correct), 128 old GSM questions, and all gains/losses. Do not select a checkpoint on these endpoints or open the official 263.",
        },
    )


def source(a):
    return (
        weights("verified") if a == "verified" else (ROOT, a) if a in LEARNED else None
    )


def layout(a):
    return a if a in ("W0", "W2", "W8") else "W8"


def train(a):
    from writer_fork_train import train_sequence

    cfg = read(DESIGN)
    plan = read(PLAN)
    archive = read(OLD / "train.json")
    assert (
        sha(PLAN) == cfg["plan_sha256"]
        and sha(OLD / "train.json") == plan["archive_sha256"]
    )
    reg, o = a.split("-")
    rows = plan["rows"]
    order = plan["orders"][o]

    def sample(i):
        src, idx = i
        if src == "target":
            r = rows[idx]
            return r["ids"], r["first"], None, False
        r = archive[idx]
        return r["ids"], r["positions"][0], None, False

    def positions(i):
        return rows[i[1]][reg] + rows[i[1]]["final"] if i[0] == "target" else []

    bank, w = weights("verified")
    train_sequence(
        a,
        ROOT,
        DESIGN,
        PLAN,
        cfg["warm"],
        order,
        sample,
        1e-5,
        0,
        32,
        len(order),
        0,
        warm_arm=w,
        warm_folder=bank,
        answer_positions=positions,
        answer_weight=0.5,
    )


def worker(s, mode, slot):
    panels = read(DESIGN)["panels"]
    arms = LEARNED if mode == "learned" else BASE
    use = TRAINED_PANELS if mode == "learned" else BASE_PANELS
    j = slot % len(arms)
    for a in arms[j:] + arms[:j]:
        generate_arm(
            s,
            a,
            use if slot % 2 else use[::-1],
            ROOT,
            sha(DESIGN),
            source(a),
            get_questions=panels.__getitem__,
            layout=layout(a),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train", "local", "x570", "diamond"))
    p.add_argument("mode", nargs="?")
    p.add_argument("slot", type=int, nargs="?", default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "train" and a.mode in LEARNED:
        train(a.mode)
    elif a.action in ("local", "x570", "diamond") and a.mode in ("base", "learned"):
        worker(a.action, a.mode, a.slot)
    else:
        p.error("invalid action or arm")
