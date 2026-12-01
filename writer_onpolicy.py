"""Re-evaluate single-token Writer interventions on the updated checkpoint's own math trajectories."""

import argparse
import hashlib
import time

import torch

from writer_action_study import DESIGN as PREVIOUS
from writer_action_study import OLD, POLICY, claim
from writer_action_study import ROOT as PARENT
from writer_followup import generate, read, route, save
from writer_kv23 import W8
from writer_placement import load
from writer_task_policy import freeze, fresh_panel, install, sha

ROOT = PARENT / "on-policy"
DESIGN = ROOT / "design.json"
PANELS = ("acquire", "fresh", "previous")
KINDS = ("arithmetic", "word")


def prepare():
    past = read(PREVIOUS)["panels"]
    trained = {r["id"] for r in read(OLD / "train.json") if r["kind"] != "c4"}
    qs, gold = fresh_panel(
        trained, [*past.values(), *read(POLICY)["panels"].values()], 768, 27112871
    )
    panels = {"acquire": qs[:384], "fresh": qs[384:], "previous": past["dev"]}
    assert len({r["id"] for rows in panels.values() for r in rows}) == 1152
    for panel in ("acquire", "fresh"):
        freeze(
            ROOT / (panel + "-gold.json"),
            {str(q["id"]): gold[str(q["id"])] for q in panels[panel]},
        )
    weights = sha(PARENT / "verified.safetensors")
    assert weights == read(PARENT / "verified-train.json")["checkpoint_sha256"]
    freeze(
        DESIGN,
        {
            "panels": panels,
            "seed": 27112871,
            "weights": weights,
            "prior": sha(PREVIOUS),
            "rule": sha(PARENT / "later/design.json"),
            "thresholds": ["never", 4, 2, 1, 0.5, 0, -0.5, -1, -2, -4, "always"],
            "protocol": "All questions, without filtering by outcomes. On the verified checkpoint's actual greedy sequence, after the first disagreement with W0 choose the first arithmetic disagreement and the closest distinct alphabetic disagreement under the archived rule. Force the conditional native token once and finish under the student. Missing site falls back to untouched student. 24 layers, original hardware, 2048 total output steps. Each intervention paired with the same untouched trajectory; previous panel is secondary. No checkpoint updates. Teacher access is charged conceptually; this is a diagnostic, no speed measurement.",
            "gate": "On acquisition only, select one arithmetic rule: act when teacher preference for its candidate minus student preference for its own candidate is at least threshold. Fit by final numeric correct count, then fewest interventions, then earlier threshold in declared order. Only after freezing fit grade the fresh panel and previous panel. Primary contrast on fresh: locked gate vs untouched. Report unconditional arithmetic and lexical rescue & harm and paired available subset. No gold or teacher free answer at runtime. Confidence obtained from current-prefix logits prior to forcing.",
        },
    )


def basefile(panel, arm, i, root=ROOT):
    folder = PARENT / "dev" if panel == "previous" else root / panel
    return folder / arm / f"{i}.json"


def checked_base(panel, arm, q, cfg, root=ROOT):
    r = read(basefile(panel, arm, q["id"], root))
    tokens = r["span_token_ids"]
    assert (r["id"], r["site"], r["arm"], r["depth"]) == (q["id"], q["site"], arm, 24)
    assert tuple(r["sources"]) == (() if arm == "W0" else W8)
    assert r["checkpoint_sha256"] == (None if arm == "W0" else cfg["weights"])
    assert r["generated_ids_sha256"] == hashlib.sha256(str(tokens).encode()).hexdigest()
    assert len(tokens) + int(r["eos"]) == r["steps"] and (
        r["eos"] or r["steps"] == 2048
    )
    return r


def worker_base(site, arm, *, root=ROOT, design=DESIGN, panels=("acquire", "fresh")):
    cfg = read(design)
    model, tok = load()
    if arm == "verified":
        assert install(model, arm, PARENT) == cfg["weights"]
    for panel in panels:
        for q in cfg["panels"][panel]:
            if q["site"] != site:
                continue
            dest = basefile(panel, arm, q["id"], root)
            with claim(dest) as own:
                if own:
                    r = generate(
                        model,
                        tok,
                        q,
                        "W0" if arm == "W0" else "W8",
                        max_new_tokens=2048,
                        record_span=(0, 2048),
                    )
                    save(
                        dest,
                        {
                            **r,
                            "arm": arm,
                            "site": site,
                            "checkpoint_sha256": None
                            if arm == "W0"
                            else cfg["weights"],
                        },
                    )


@torch.inference_mode()
def worker_sites(
    site, phase, *, root=ROOT, design=DESIGN, panels=("previous", "acquire", "fresh")
):
    from writer_action_later import candidates, token_category
    from writer_task_fork import intervene

    cfg = read(design)
    model, tok = load()
    if phase == "force":
        assert install(model, "verified", PARENT) == cfg["weights"]
    category = token_category(tok)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    design_sha = sha(design)
    pending = [(p, q) for p in panels for q in cfg["panels"][p] if q["site"] == site]
    while pending:
        retry = []
        finished = 0
        for panel, q in pending:
            i = q["id"]
            folder = root / panel
            sel = folder / "selection" / f"{i}.json"
            if phase == "select":
                if sel.exists():
                    continue
                if not all(
                    basefile(panel, arm, i, root).exists() for arm in ("verified", "W0")
                ):
                    retry.append((panel, q))
                    continue
                with claim(sel) as own:
                    if not own:
                        continue
                    student = checked_base(panel, "verified", q, cfg, root)
                    teacher = checked_base(panel, "W0", q, cfg, root)
                    x, y = student["span_token_ids"], teacher["span_token_ids"]
                    d = next(
                        (j for j, (a, b) in enumerate(zip(x, y)) if a != b),
                        min(len(x), len(y)),
                    )
                    with route(model, (), 24):
                        items, scanned = candidates(
                            model,
                            tok,
                            {**q, "at": d, "native_tokens": y[d : d + 1]},
                            x,
                            category,
                            stops,
                            teacher_margin=True,
                        )
                    save(
                        sel,
                        {
                            "id": i,
                            "site": site,
                            "first": d,
                            "items": items,
                            "scanned": scanned,
                            "design_sha256": design_sha,
                            "student_tokens_sha256": student["generated_ids_sha256"],
                            "native_tokens_sha256": teacher["generated_ids_sha256"],
                        },
                    )
                    finished += 1
                continue
            if not sel.exists():
                retry.append((panel, q))
                continue
            points = read(sel)
            for kind, pt in points["items"].items():
                dest = folder / kind / f"{i}.json"
                if pt is None or dest.exists():
                    continue
                with claim(dest) as own:
                    if not own:
                        continue
                    student = checked_base(panel, "verified", q, cfg, root)
                    x = student["span_token_ids"]
                    at = pt["at"]
                    assert points["first"] < at and x[at] == pt["warm"] != pt["teacher"]
                    case = {
                        **q,
                        "at": at,
                        "shared": x[:at],
                        "w8_next": x[at],
                        "native_tokens": [pt["teacher"]],
                        "native_ended": False,
                    }
                    r = intervene(model, tok, case, "native-one", measure_margin=True)
                    assert r["changed_greedy_steps"] == r["forced_steps"] == 1
                    save(
                        dest,
                        {
                            **r,
                            "arm": kind,
                            "point": pt,
                            "design_sha256": design_sha,
                            "checkpoint_sha256": cfg["weights"],
                        },
                    )
                    finished += 1
        pending = retry
        if pending and not finished:
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    parser.add_argument(
        "phase", nargs="?", choices=("W0", "verified", "select", "force")
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.phase is None:
        parser.error("choose W0, verified, select, or force for a worker")
    elif args.phase in ("select", "force"):
        worker_sites(args.action, args.phase)
    else:
        worker_base(args.action, args.phase)
