"""Recover GSM8K answers from saved generations, then score frozen, gold-blind readings."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results/early-cycles"
NUM = r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
UNITS = r"(?:dollars?|cents?|percent|hours?|minutes?|days?|weeks?|years?|miles?|kilometers?|meters?|feet|pounds?|people|students?|books?|tickets?|apples?)"
FINAL = re.compile(
    rf"(?:^|\n)\s*(?:\#{{2,}}|(?:final\s+answer|answer)\s*[:=])\s*"
    rf"[*\s$`]*(?:\\boxed\s*\{{\s*[$\s]*)?(?P<n>{NUM})\s*"
    rf"[}}`*$\s]*(?:%|{UNITS})?[.!*\s]*\Z",
    re.IGNORECASE,
)
BOXED = re.compile(rf"\\boxed\s*\{{\s*\$?\s*(?P<n>{NUM})\s*\}}[.$*\s]*\Z")
NUMBER_WORD = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|"
    r"half|quarter|none|nothing|dozen|twice|double|both|single|no more|no money|free)\b",
    re.IGNORECASE,
)
REVIEWERS = ("luna", "math", "text")


def read(path):
    return json.loads(path.read_text())


def relative_files():
    study = read(RUN / "study.json")
    late = ROOT / "results/whole-block"
    for panel, prefix in (("primary", ""), ("replication", "rep-")):
        teacher = ROOT / "results/adaptive-29/full35.json" if not prefix else late / "rep-base35.json"
        yield panel, "full35", teacher
        previous = ["drop25-cycle", "drop30-cycle"]
        if not prefix:
            previous += ["zero25", "zero30"]
        for arm in previous:
            yield panel, arm, late / f"{prefix}{arm}.json"
        arms = [*study["raw"], *study["trained"]]
        if prefix:
            arms += study["replication_component_controls"]
        for arm in arms:
            yield panel, arm, RUN / f"{prefix}{arm}.json"


def answer_key(qid, text):
    return hashlib.sha256(f"{qid}\0{text}".encode()).hexdigest()[:16]


def automatic(text):
    for pattern in (FINAL, BOXED):
        match = pattern.search(text)
        if match:
            return {
                "answer": str(Decimal(match["n"].replace(",", "").replace("−", "-"))),
                "evidence": match.group().strip(),
                "note": "explicit_final_field",
            }
    if not re.search(r"\d", text) and not NUMBER_WORD.search(text) and text.isascii():
        return {"answer": None, "evidence": "", "note": "no_numeric_expression"}
    return None


def extract(r):
    parsed = automatic(r["text"])
    if parsed is not None or not r["eos"]:
        return parsed
    # A completed response frequently puts just the numeric answer on its own final line.
    # Restrict to a separate paragraph (or a reply consisting solely of that number).
    paragraph = r["text"].strip().rsplit("\n\n", 1)[-1].strip()
    match = re.fullmatch(rf"[*$` ]*(?P<value>{NUM})[%*$.` ]*", paragraph)
    if match:
        return {
            "answer": str(Decimal(match["value"].replace(",", "").replace("−", "-"))),
            "evidence": paragraph,
            "note": "isolated_numeric_final_paragraph_at_eos",
        }
    return None


def corpus(*, scoring=False):
    by_key, instances = {}, []
    for panel, arm, path in relative_files():
        for row in read(path)["records"]:
            (m,) = row["modes"].values()
            text = m["text"]
            key = answer_key(row["id"], text)
            entry = (int(row["id"]), text)
            if key in by_key and by_key[key] != entry:
                raise ValueError("Answer key collision")
            by_key[key] = entry
            if scoring:
                instances.append((panel, arm, int(row["id"]), key, m["eos"], row["gold"]))
    return by_key, instances


def question_texts(path):
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as data:
        return pa.ipc.open_stream(data).read_all().column("question").to_pylist()


def prepare(work, questions):
    work.mkdir(parents=True, exist_ok=True)
    if questions is None:
        questions = Path(read(ROOT / "results/front-three/data.json")["sources"]["gsm8k"]["path"])
    prompts = question_texts(questions)
    texts, _ = corpus()
    pending = [key for key in sorted(texts) if automatic(texts[key][1]) is None]
    for i, reviewer in enumerate(REVIEWERS):
        path = work / (reviewer + "-input.jsonl")
        with path.with_suffix(".tmp").open("w") as out:
            for key in pending[i :: len(REVIEWERS)]:
                qid, text = texts[key]
                print(json.dumps({"id": key, "question": prompts[qid], "output": text}), file=out)
        path.with_suffix(".tmp").replace(path)
    print(f"{len(texts)} distinct responses; {len(pending)} sent for reading")


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checked_reading(row, text):
    value = row["answer"]
    if value is not None:
        if not isinstance(value, str) or not re.fullmatch(r"[+-]?\d+(?:\.\d+|/[1-9]\d*)?", value):
            raise ValueError(f"Expected an exact numeric string for {row['id']}: {value!r}")
        if not row["evidence"] or row["evidence"] not in text:
            raise ValueError(f"Missing verbatim evidence for {row['id']}")
    if not row["note"]:
        raise ValueError(f"Missing reason for {row['id']}")
    basis = row.get("basis", "unresolved" if value is None else "stated")
    if basis not in {"unresolved", "stated", "expression"} or (value is None) != (basis == "unresolved"):
        raise ValueError(f"Inconsistent extraction basis for {row['id']}")
    return {**{k: row[k] for k in ("answer", "evidence", "note")}, "basis": basis}


def freeze(work):
    texts, _ = corpus()
    readings = {}
    for key, (_, text) in texts.items():
        parsed = automatic(text)
        if parsed is not None:
            readings[key] = {"id": key, "source": "rule", **checked_reading({"id": key, **parsed}, text)}
    pending = set(texts) - readings.keys()
    for reviewer in REVIEWERS:
        assigned = {r["id"] for r in jsonlines(work / f"{reviewer}-input.jsonl")}
        received = jsonlines(work / f"{reviewer}-output.jsonl")
        if {r["id"] for r in received} != assigned or len(received) != len(assigned):
            raise ValueError(f"Missing or repeated review in {reviewer}")
        for row in received:
            key = row["id"]
            if key not in pending or key in readings:
                raise ValueError(f"Duplicate reading for {key}")
            readings[key] = {"id": key, "source": f"luna/{reviewer}", **checked_reading(row, texts[key][1])}
    # A second blind reader may resolve cases where the first quotation refers to an intermediate quantity.
    adjudications = work / "adjudicated.jsonl"
    if adjudications.exists():
        for row in jsonlines(adjudications):
            key = row["id"]
            prior = readings[key]
            readings[key] = {
                "id": key,
                "source": "blind_second_read",
                "initial": prior,
                **checked_reading(row, texts[key][1]),
            }
    if set(texts) != readings.keys():
        raise ValueError("Review coverage does not match the source generations")
    for reviewer in REVIEWERS:
        for phase in ("second", "formula"):
            path = work / f"{reviewer}-{phase}-output.jsonl"
            if not path.is_file():
                continue
            assigned = {row["id"] for row in jsonlines(work / f"{reviewer}-{phase}.jsonl")}
            replies = jsonlines(path)
            seen = {row["id"] for row in replies}
            if len(seen) != len(replies) or seen - assigned or (phase == "formula" and seen != assigned):
                raise ValueError(f"Unexpected ids in {path}")
            for row in replies:
                key = row["id"]
                proposal = {k: row[k] for k in ("answer", "evidence", "note")}
                evidence = proposal["evidence"]
                readings[key].setdefault("other_readings", []).append(
                    {
                        "reviewer": reviewer,
                        "phase": phase,
                        **proposal,
                        "verbatim": bool(evidence) and evidence in texts[key][1],
                    }
                )
    path = RUN / "blind-readings.jsonl"
    with path.with_suffix(".tmp").open("w") as out:
        for key in sorted(readings):
            print(json.dumps(readings[key], ensure_ascii=False), file=out)
    path.with_suffix(".tmp").replace(path)


def score(questions):
    if questions is None:
        questions = Path(read(ROOT / "results/front-three/data.json")["sources"]["gsm8k"]["path"])
    prompts = question_texts(questions)
    frozen = RUN / "blind-readings.jsonl"
    readings = {r["id"]: r for r in jsonlines(frozen)}
    texts, instances = corpus(scoring=True)
    if readings.keys() != set(texts):
        raise ValueError("Generation content has changed since review")
    old = read(RUN / "math-results.json")
    prior = {
        (panel, arm, row["id"]): (answer, row["gold"])
        for panel in ("primary", "replication")
        for row in old[panel]["final_answers"]
        for arm, answer in row["final"].items()
    }
    if len(prior) != len(instances):
        raise ValueError("Report panels and raw generations differ")
    teachers = {
        (panel, qid): readings[key]["answer"] for panel, arm, qid, key, _, _ in instances if arm == "full35"
    }
    counts = {}
    path = RUN / "recovered-answers.csv"
    with path.with_suffix(".tmp").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "panel",
                "arm",
                "question_id",
                "question",
                "model_answer",
                "basis",
                "last_numeric_token_if_unresolved",
                "gold",
                "correct",
                "same_final_as_teacher",
                "strict_answer",
                "eos",
                "source",
                "evidence",
                "note",
                "response_id",
                "original_response",
            )
        )
        for panel, arm, qid, key, eos, gold in instances:
            r = readings[key]
            answer = Fraction(r["answer"]) if r["answer"] is not None else None
            strict, old_gold = prior[panel, arm, qid]
            if Decimal(gold) != Decimal(old_gold):
                raise ValueError("Reference answer mismatch")
            teacher = teachers[panel, qid]
            same = answer is not None and teacher is not None and answer == Fraction(teacher)
            correct = answer == Fraction(gold)
            unverified = None
            if answer is None:
                matches = re.findall(NUM, texts[key][1])
                if matches:
                    unverified = matches[-1]
            strict_correct = strict is not None and Decimal(strict) == Decimal(gold)
            totals = counts.setdefault(panel, {}).setdefault(arm, Counter())
            totals.update(
                {
                    "n": 1,
                    "extracted": answer is not None,
                    "correct": correct,
                    "teacher_agreement": same,
                    "strict_correct": strict_correct,
                    "new_correct": correct and not strict_correct,
                    "lost_correct": strict_correct and not correct,
                    "correct_without_eos": correct and not eos,
                    "from_expression": r["basis"] == "expression",
                    "correct_from_expression": correct and r["basis"] == "expression",
                    "newly_extracted": answer is not None and strict is None,
                    "unresolved_with_numeric_token": unverified is not None,
                }
            )
            writer.writerow(
                (
                    panel,
                    arm,
                    qid,
                    prompts[qid],
                    r["answer"],
                    r["basis"],
                    unverified,
                    gold,
                    int(correct),
                    int(same),
                    strict,
                    int(eos),
                    r["source"],
                    r["evidence"],
                    r["note"],
                    key,
                    texts[key][1],
                )
            )
    path.with_suffix(".tmp").replace(path)
    for panel, arms in counts.items():
        for arm, totals in arms.items():
            baseline = old[panel]["counts"][arm]
            if totals["n"] != baseline["n"] or totals["strict_correct"] != baseline["correct"]:
                raise ValueError(f"Strict baseline differs for {panel}/{arm}")
    summary = {
        "response_count": len(instances),
        "distinct_responses": len(texts),
        "frozen_readings_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "counts": counts,
        "distinct_by_source": dict(Counter(r["source"] for r in readings.values())),
    }
    path = RUN / "recovery-summary.json"
    path.with_suffix(".tmp").write_text(json.dumps(summary, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    for panel, arms in counts.items():
        print(panel, [(a, t["extracted"], t["correct"], t["teacher_agreement"]) for a, t in arms.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "freeze", "score"):
        p = sub.add_parser(action)
        if action != "score":
            p.add_argument("work", type=Path)
        if action != "freeze":
            p.add_argument("--questions", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work, args.questions)
    elif args.action == "freeze":
        freeze(args.work)
    else:
        score(args.questions)
