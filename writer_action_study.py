"""Acquire disjoint questions and compare math-outcome-verified W8 supervision with a matched control."""

import argparse
import fcntl
from contextlib import contextmanager

from writer_followup import generate, read, save
from writer_fork_study import DESIGN as PREVIOUS
from writer_fork_study import OLD
from writer_fork_study import ROOT as PREVIOUS_ROOT
from writer_kv23 import RUN
from writer_placement import load
from writer_task_policy import DESIGN as POLICY
from writer_task_policy import freeze, fresh_panel, install, sha

ROOT = RUN / "action-supervision"
DESIGN = ROOT / "design.json"
CASES = ROOT / "calibration-forks.json"
PLAN = ROOT / "train-plan.json"
PILOT = PREVIOUS_ROOT / "warm-intervention-scores.json"
LEARNED = ("verified", "observed")
BASE = ("W0", "uniform")


@contextmanager
def claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".claim").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield not path.exists()


def prepare():
    past = read(POLICY)["panels"]
    old = read(PREVIOUS)["panels"]["new"]
    excluded = [past["fresh"], past["previous"], old]
    trained = {r["id"] for r in read(OLD / "train.json") if r["kind"] != "c4"}
    questions, gold = fresh_panel(trained, excluded, 1408, 27112861)
    calibration, dev = questions[:1024], questions[1024:]
    pilot = read(PILOT)
    assert pilot["plan_sha256"] == sha(PREVIOUS_ROOT / "warm-training-errors.json")
    assert len(pilot["verified_training_pairs"]) == 15 and pilot["n"] == 31
    assert not (
        {q["id"] for q in questions}
        & (trained | {q["id"] for qs in excluded for q in qs})
    )
    for name, qs in (("calibration", calibration), ("dev", dev)):
        freeze(
            ROOT / (name + "-gold.json"), {str(q["id"]): gold[str(q["id"])] for q in qs}
        )
    freeze(
        DESIGN,
        {
            "seed": 27112861,
            "panels": {"calibration": calibration, "dev": dev, "prior": old},
            "warm_sha256": sha(OLD / "uniform.safetensors"),
            "pilot_sha256": sha(PILOT),
            "warm_train_sha256": sha(OLD / "train.json"),
            "epochs": 4,
            "lr": 1e-5,
            "ce_weight": 0.25,
            "match_seed": 27112862,
            "order_seed": 27112863,
            "protocol": "Freeze 1024 previously unused GSM8K training questions for label acquisition and a separate 384 for paired free-generation evaluation. Run native and warm at full 24 layers. Force just the native next token in the warm model on every opposite-correctness calibration case, then continue greedily. Include all nonterminal training decisions from the archived 31 pilot disagreements and the new disagreements. The verified arm supervises only a recover or preserve decision whose one-token intervention reverses final numeric correctness. The observational control takes a fixed seeded random sample without replacement of the same size within each pool and direction, selected without using the intervention outcome. Both arms visit the same histories in the same order with identical warm KL locations and ordinary math and C4 rehearsal. Final checkpoint, 4 epochs, one preferred-token CE at selected forks. No tuning on either evaluation panel.",
            "primary": "Final numeric correctness on 384 fresh questions: verified vs warm and verified vs observational control, paired simultaneous 95% intervals. Previous 384 questions secondary. No official test generation. Distinguish selection coverage, learned fork preference, and math. Independently measure fixed-prefix behavior and spontaneous arrival on the new evaluation disagreements.",
        },
    )


def worker(site, mode):
    from writer_task_fork import intervene

    model, tok = load()
    cfg = read(DESIGN)
    if mode in ("intervene", "dev-intervene"):
        panel = "calibration" if mode == "intervene" else "dev"
        output = "forced" if panel == "calibration" else "dev-forced"
        assert install(model, "uniform") == cfg["warm_sha256"]
        for q in read(ROOT / (panel + "-forks.json"))["cases"]:
            if q["site"] != site:
                continue
            f = ROOT / output / f"{q['id']}.json"
            if f.exists():
                continue
            with claim(f) as owned:
                if owned:
                    r = intervene(model, tok, q, "native-one")
                    assert r["changed_greedy_steps"] == r["forced_steps"] == 1
                    save(f, {**r, "checkpoint_sha256": cfg["warm_sha256"]})
        return
    arms = BASE if mode == "base" else LEARNED if mode == "learn-a" else LEARNED[::-1]
    panels = ("calibration", "dev") if mode == "base" else ("dev", "prior")
    for arm in arms:
        digest = (
            None
            if arm == "W0"
            else install(model, arm, OLD if arm == "uniform" else ROOT)
        )
        for panel in panels:
            for q in cfg["panels"][panel]:
                if q["site"] != site:
                    continue
                f = ROOT / panel / arm / f"{q['id']}.json"
                if f.exists():
                    continue
                with claim(f) as owned:
                    if owned:
                        r = generate(
                            model,
                            tok,
                            q,
                            "W0" if arm == "W0" else "W8",
                            max_new_tokens=2048,
                            record_span=(0, 2048) if panel != "prior" else None,
                        )
                        save(
                            f,
                            {
                                **r,
                                "site": site,
                                "arm": arm,
                                "checkpoint_sha256": digest,
                            },
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "local", "diamond", "x570"))
    p.add_argument(
        "mode",
        nargs="?",
        choices=("base", "intervene", "dev-intervene", "learn-a", "learn-b"),
    )
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    else:
        worker(a.action, a.mode)
