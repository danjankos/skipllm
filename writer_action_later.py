"""Probe later arithmetic and nearby lexical choices on the exact deployed Writer trajectory."""

import argparse
import functools
import re
from fractions import Fraction

import torch

from answer_recovery import answer_key
from writer_action_study import CASES, DESIGN, ROOT, claim
from writer_followup import read, route, save
from writer_placement import load
from writer_task_fork import intervene
from writer_task_policy import freeze, install, sha
from writer_trial import conditional

FOLDER = ROOT / "later"
TYPES = ("arithmetic", "word")
SPEC = FOLDER / "design.json"


def paths(panel):
    if panel == "calibration":
        return FOLDER, CASES
    if panel == "dev":
        return ROOT / "dev-later", ROOT / "dev-forks.json"
    raise ValueError(panel)


def prepare(panel="calibration"):
    if panel == "dev":
        folder, forks = paths(panel)
        freeze(
            folder / "design.json",
            {
                "rule_sha256": sha(SPEC),
                "panel_sha256": sha(forks),
                "scope": "Apply the locked arithmetic and lexical selection and intervention protocol unchanged to all native/warm opposite-correctness questions on the distinct 384-question development panel. Diagnostic evaluation only. No model updates, selection, or training data from this panel.",
            },
        )
        return
    freeze(
        SPEC,
        {
            "parent_sha256": sha(DESIGN),
            "study": "Exploratory calibration-only. On each new native/warm opposite-outcome question, feed the warm model's actual free tokens back through native Qwen's incremental cache on the original hardware. After the first fork, select the first nonterminal disagreement where either decoded token (ignoring outer whitespace) is a numeral or one arithmetic symbol. Also select the nearest other disagreement after the first fork where both tokens consist of ASCII letters, breaking distance ties toward earlier positions. No requirement that an equation is present. Intervene with the single conditional native token at each selected site in the same frozen warm model and then let it finish. Count new recoverable or protectable questions relative to the first-token intervention. Compare arithmetic vs word only on paired available sites. These actions never enter either primary training arm.",
        },
    )


def token_category(tok):
    @functools.lru_cache(None)
    def category(t):
        value = tok.decode([t]).strip()
        if re.fullmatch(r"[0-9]+(?:[.,][0-9]+)*|[+*/=×÷−%-]", value):
            return "arithmetic"
        return "word" if re.fullmatch(r"[A-Za-z]+", value) else "other"

    return category


def candidates(model, tok, q, tokens, category, stops, *, teacher_margin=False):
    first = q["at"]
    item = {a: None for a in TYPES}
    lexical = None
    scanned = 0
    if first >= len(tokens):
        return item, scanned
    native = conditional(model, torch.tensor([q["ids"]], device=model.device))
    for i, w in enumerate(tokens):
        t = int(native.logits[0, -1].argmax())
        scanned = i + 1
        if i <= first:
            if i < first:
                assert t == w
            else:
                assert (
                    (t in stops)
                    if not q["native_tokens"]
                    else t == q["native_tokens"][0]
                )
        elif t != w and t not in stops:
            a, b = category(w), category(t)
            candidate = {"at": i, "warm": w, "teacher": t}
            if teacher_margin:
                logits = native.logits[0, -1]
                candidate["teacher_margin"] = float(logits[t]) - float(logits[w])
            if "arithmetic" in (a, b) and item["arithmetic"] is None:
                item["arithmetic"] = candidate
                item["word"] = lexical
            elif a == b == "word":
                if item["arithmetic"] is None:
                    lexical = candidate
                else:
                    m = item["arithmetic"]["at"]
                    if item["word"] is None or i - m < m - item["word"]["at"]:
                        item["word"] = candidate
                    break
        if (
            item["arithmetic"]
            and item["word"]
            and i - item["arithmetic"]["at"]
            >= abs(item["word"]["at"] - item["arithmetic"]["at"])
        ):
            break
        if i + 1 < len(tokens):
            native = conditional(
                model, torch.tensor([[w]], device=model.device), native.past_key_values
            )
    return item, scanned


@torch.inference_mode()
def worker(site, panel="calibration"):
    folder, forks = paths(panel)
    cfg = read(DESIGN)
    model, tok = load()
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}

    category = token_category(tok)

    qs = [q for q in read(forks)["cases"] if q["site"] == site]
    for q in qs:
        path = folder / "selection" / f"{q['id']}.json"
        if path.exists():
            continue
        with claim(path) as owned:
            if owned:
                r = read(ROOT / panel / "uniform" / f"{q['id']}.json")
                assert r["generated_ids_sha256"] == q["warm_sha256"]
                # Match the same full prompt forward used by greedy_decode().
                with route(model, (), 24):
                    items, steps = candidates(
                        model, tok, q, r["span_token_ids"], category, stops
                    )
                save(
                    path,
                    {
                        "id": q["id"],
                        "site": site,
                        "items": items,
                        "scanned": steps,
                        "design_sha256": sha(folder / "design.json"),
                        "warm_sha256": q["warm_sha256"],
                    },
                )
    assert install(model, "uniform") == cfg["warm_sha256"]
    for q in qs:
        path = folder / "selection" / f"{q['id']}.json"
        if not path.exists():
            continue
        items = read(path)["items"]
        for a in TYPES:
            point = items[a]
            f = folder / a / f"{q['id']}.json"
            if point is None or f.exists():
                continue
            with claim(f) as owned:
                if owned:
                    warm = read(ROOT / panel / "uniform" / f"{q['id']}.json")[
                        "span_token_ids"
                    ]
                    at = point["at"]
                    assert (
                        at > q["at"] and warm[at] == point["warm"] != point["teacher"]
                    )
                    case = {
                        **q,
                        "shared": warm[:at],
                        "at": at,
                        "w8_next": warm[at],
                        "native_tokens": [point["teacher"]],
                        "native_ended": False,
                    }
                    r = intervene(model, tok, case, "native-one")
                    assert r["changed_greedy_steps"] == r["forced_steps"] == 1
                    save(
                        f,
                        {
                            **r,
                            "arm": a,
                            "checkpoint_sha256": cfg["warm_sha256"],
                            "point": point,
                        },
                    )


def samples(partial, panel="calibration"):
    folder, forks = paths(panel)
    expected_checkpoint = read(DESIGN)["warm_sha256"]
    rule_digest = sha(folder / "design.json")
    for q in read(forks)["cases"]:
        selection_path = folder / "selection" / f"{q['id']}.json"
        if partial and not selection_path.exists():
            continue
        selected = read(selection_path)
        assert (
            selected["id"],
            selected["site"],
            selected["design_sha256"],
            selected["warm_sha256"],
        ) == (q["id"], q["site"], rule_digest, q["warm_sha256"])
        for a in TYPES:
            f = folder / a / f"{q['id']}.json"
            if not f.exists():
                if not partial:
                    assert (
                        read(folder / "selection" / f"{q['id']}.json")["items"][a]
                        is None
                    )
                continue
            r = read(f)
            assert (
                r["point"] == selected["items"][a]
                and r["checkpoint_sha256"] == expected_checkpoint
            )
            assert (
                r["point"]["at"] > q["at"]
                and r["point"]["warm"] != r["point"]["teacher"]
            )
            assert (
                r["id"],
                r["site"],
                r["arm"],
                r["depth"],
                r["checked_common_prefix"],
            ) == (q["id"], q["site"], a, 24, r["point"]["at"])
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[
                q["site"]
            ] in r["gpu"]
            assert (r["eos"] or r["steps"] == 2048) and r["changed_greedy_steps"] == r[
                "forced_steps"
            ] == 1
            yield q, r, answer_key(f"qwen-retention-train-{q['id']}", r["text"])


def report(panel="calibration"):
    from statistics import median

    from writer_action_score import scores
    from writer_action_study import PLAN
    from writer_followup_score import extract, math_pair
    from writer_kv23_score import blind_readings

    folder, forks = paths(panel)
    qs = read(forks)["cases"]
    gold = read(ROOT / (panel + "-gold.json"))
    blind = blind_readings()
    if panel == "dev":
        scored = scores("dev-forced", ("native-one",))
        if scored is None:
            return False
        first = scored["native-one"]
    else:
        first = {int(i): v for i, v in read(PLAN)["interventions"].items()}
    outcomes = {a: {} for a in TYPES}
    verified = []
    for q, r, key in samples(False, panel):
        v = blind.get(key) or extract(r)
        if v is None:
            return False
        i = q["id"]
        a = r["arm"]
        warm = q["group"] == "preserve"
        correct = v["answer"] is not None and Fraction(v["answer"]) == Fraction(
            gold[str(i)]
        )
        outcomes[a][i] = {
            "answer": v["answer"],
            "correct": correct,
            "key": key,
            "group": q["group"],
            "changed": warm != correct,
            "position": r["point"]["at"],
            "eos": r["eos"],
        }
        if warm != correct and panel == "calibration":
            pt = r["point"]
            tokens = read(ROOT / panel / "uniform" / f"{i}.json")["span_token_ids"]
            verified.append(
                {
                    "id": i,
                    "type": a,
                    "group": q["group"],
                    "input_ids": q["ids"] + tokens[: pt["at"]],
                    "winner_token": pt["warm"] if warm else pt["teacher"],
                    "loser_token": pt["teacher"] if warm else pt["warm"],
                }
            )
    groups = {}
    for name in ("recover", "preserve"):
        ids = [q["id"] for q in qs if q["group"] == name]
        warm = name == "preserve"
        bad = {i for i in ids if first[i]["correct"] != warm}
        additional = {
            a: {i for i in ids if i in outcomes[a] and outcomes[a][i]["changed"]}
            for a in TYPES
        }
        paired_ids = sorted(
            set(ids) & outcomes["arithmetic"].keys() & outcomes["word"].keys()
        )
        distances = {
            i: abs(
                outcomes["arithmetic"][i]["position"] - outcomes["word"][i]["position"]
            )
            for i in paired_ids
        }
        nearby = [i for i, d in distances.items() if d <= 32]
        groups[name] = {
            "n": len(ids),
            "first_changed": len(bad),
            "paired_n": len(paired_ids),
            "median_distance_paired": median(distances.values()) if distances else None,
            "paired_within_32": math_pair(
                outcomes["arithmetic"], outcomes["word"], nearby
            )
            if nearby
            else None,
            "sites": {
                a: {
                    "available": sum(i in outcomes[a] for i in ids),
                    "changed": len(v),
                    "new_beyond_first": len(v - bad),
                    "median_position": median(
                        outcomes[a][i]["position"] for i in ids if i in outcomes[a]
                    )
                    if any(i in outcomes[a] for i in ids)
                    else None,
                }
                for a, v in additional.items()
            },
            "any_site_changed": len(bad.union(*additional.values())),
            "paired_math_vs_word": math_pair(
                outcomes["arithmetic"], outcomes["word"], paired_ids
            )
            if paired_ids
            else None,
        }
    paired = sorted(outcomes["arithmetic"].keys() & outcomes["word"].keys())
    changed = {
        a: {i: {"correct": v["changed"]} for i, v in d.items()}
        for a, d in outcomes.items()
    }
    within_32 = [
        i
        for i in paired
        if abs(outcomes["arithmetic"][i]["position"] - outcomes["word"][i]["position"])
        <= 32
    ]
    before_tail = []
    for i in paired:
        warm = read(ROOT / panel / "uniform" / f"{i}.json")
        last_site = max(outcomes[a][i]["position"] for a in TYPES)
        # Exclude both the substituted token and EOS from remaining response length.
        if warm["eos"] and warm["steps"] - last_site - 2 >= 32:
            before_tail.append(i)
    matched_effect = {
        label: math_pair(changed["arithmetic"], changed["word"], subset)
        if subset
        else None
        for label, subset in (
            ("all_paired", paired),
            ("within_32", within_32),
            ("both_before_last_32_answer_tokens", before_tail),
        )
    }
    save(
        folder / "scores.json",
        {
            "scope": panel
            + "; secondary diagnostics, no parameters trained on these labels",
            "groups": groups,
            "paired_effect_on_correctness": matched_effect,
            "rows": outcomes,
            "supplemental_pairs": verified,
        },
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "local", "x570", "diamond", "report"))
    p.add_argument("--panel", choices=("calibration", "dev"), default="calibration")
    args = p.parse_args()
    a = args.action
    if a == "prepare":
        prepare(args.panel)
    elif a == "report":
        print(report(args.panel))
    else:
        worker(a, args.panel)
