"""Replay existing 12.8 Mbit runs without changing training artifacts."""
from collections import Counter
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_selector import Probe
from native_reader_pointer import write_json
from native_reader_route_eval import generate

BATCH = 64
SEED = 147
BASE = Path("results/native-reader/capacity/d192-n40000-s147/report-dynamic-fmt-multicopy")
RUN = "from-e1040-lr0.0003-s12000-keyed-sample"
BASE_RUN = BASE / f"dynamic-{RUN}-graph"
SAFE_RUN = BASE / f"dynamic-{RUN}-nonclosed-deep0.15-graph"
FIXED_RUN = BASE / f"fixed36-{RUN}-graph"


def net_at(run):
    net = narrow_factory(1.)("full36", SEED)
    net.load_state_dict(load_file(str(run / "step-12000.safetensors")))
    return net.to(device="cuda", dtype=torch.bfloat16).eval()


def cases(db, split):
    return dyn.report_cases(db, split, 256, dyn.HELD_OUT)


@torch.inference_mode()
def roll(net, data, *, template=False, skipped=0, probe=None, cutoff=None):
    ids, weight = data
    out = []
    for start in range(0, len(ids), BATCH):
        sl = slice(start, start + BATCH)
        gold = ids[sl, cap.PREFIX:]
        limit = gold.shape[1] + 4
        plan = dyn.template_plan(weight[sl], limit) if template else None
        seq, routes = generate(net, ids[sl, :cap.PREFIX], limit, skipped=skipped,
                               probe=probe, threshold=cutoff, short_plan=plan)
        for seq_row, route in zip(seq, routes, strict=True):
            eos = np.flatnonzero(seq_row == cap.EOS)
            length = int(eos[0]) + 1 if eos.size else len(seq_row)
            out.append((seq_row[:length], route[:length]))
    return out


def kind_at(gold, roles, i):
    if gold[i] == cap.EOS:
        return "eos"
    return {3: "copy", 6: "closed"}.get(roles[i], "format")


def first(row, route, gold, roles):
    n = min(len(row), len(gold))
    idx = np.flatnonzero(row[:n] != gold[:n])
    if idx.size:
        i = int(idx[0])
        return i, kind_at(gold, roles, i) + ("_short" if route[i] else "_deep")
    if len(row) != len(gold):
        return n, "length"
    return None, None


def stats(out, data):
    ids, weights = data
    gold = ids[:, cap.PREFIX:]
    errors = Counter()
    exact = 0
    for (row, route), g, w in zip(out, gold, weights, strict=True):
        _, reason = first(row, route, g, w)
        if reason is None:
            exact += 1
        else:
            errors[reason] += 1
    return {
        "exact": exact,
        "short_fraction": sum(int(r.sum()) for _, r in out) / sum(len(r) for _, r in out),
        "first_errors": dict(errors),
    }


def copy_cases(data, db):
    ids, weights = data
    for j, (seq, w) in enumerate(zip(ids, weights, strict=True)):
        entity = int((seq[2]-cap.HI)*(cap.SHAPE.vocab-cap.LO) + seq[3]-cap.LO)
        for i in np.flatnonzero(w == 3):
            pos = int(i)
            attr = int(seq[cap.PREFIX + pos//4*4])
            desired = int(seq[cap.PREFIX + pos])
            stored = int(db[entity, attr-cap.ATTR])
            assert seq[6 + 2*(pos//4)] == desired
            yield j, pos, entity, attr, desired, stored


def classify_value(guess, prompt, table):
    if not cap.VALUE <= guess < cap.VALUE + cap.VALUES:
        return "non_value"
    if guess == prompt:
        return "prompt_correct"
    if guess == table:
        return "database_value"
    return "other_value"


def audit_copies(out, data, db):
    counts = Counter()
    indexed_counts = Counter()
    instances = []
    collisions = 0
    for j, pos, entity, attr, target, table in copy_cases(data, db):
        seq, route = out[j]
        occurrence = np.flatnonzero(seq == attr)
        guess = None
        if occurrence.size != 1:
            status = "missing_attr" if not occurrence.size else "repeated_attr"
        else:
            tail = seq[occurrence[0]+1:]
            stop = np.flatnonzero((tail == cap.STOP) | (tail == cap.EOS)
                                  | ((tail >= cap.ATTR) & (tail < cap.ATTR+cap.ATTRIBUTES)))
            block = tail[:stop[0]] if stop.size else tail
            guesses = block[(block >= cap.VALUE) & (block < cap.VALUE+cap.VALUES)]
            if guesses.size == 1:
                guess = int(guesses[0])
                status = classify_value(guess, target, table)
            else:
                status = "no_value" if not guesses.size else "multiple_values"
        direct = int(seq[pos]) if pos < len(seq) else None
        indexed = classify_value(direct, target, table) if direct is not None else "missing_step"
        counts[status] += 1
        indexed_counts[indexed] += 1
        collisions += int(target == table)
        instances.append(dict(case=j, entity=entity, slot=pos, attr=attr-cap.ATTR,
                              prompt=target, database=table, emitted=guess,
                              emitted_at_target_pos=direct, status=status,
                              short_at_target_pos=bool(route[pos]) if pos < len(route) else None))
    return dict(counts=dict(counts), indexed_counts=dict(indexed_counts),
                target_equals_database=collisions, fields=instances)


@torch.inference_mode()
def teacher_tables(net, data, probe=None):
    ids, _ = data
    steps = ids.shape[1] - cap.PREFIX
    depths = []
    for start in range(0, len(ids), BATCH):
        source = torch.as_tensor(ids[start:start+BATCH], device="cuda")
        n = source.shape[0]
        cache = net.allocate(n, cap.PREFIX + steps)
        deep = torch.ones(n, device="cuda", dtype=torch.bool)
        shallow = torch.zeros_like(deep)
        h, a, b = [], [], []
        for i in range(steps):
            x = source[:, :cap.PREFIX] if i == 0 else source[:, cap.PREFIX+i-1:cap.PREFIX+i]
            pos = 0 if i == 0 else cap.PREFIX + i-1

            def full_router(features):
                if probe is not None:
                    h.append(probe(features.float())[:, 0])
                return deep

            a.append(net(x, (), cache, pos, True, router=full_router, last_reader_only=True)[:, 0].argmax(-1))
            b.append(net(x, (), cache, pos, True, router=lambda _: shallow, last_reader_only=True)[:, 0].argmax(-1))
        tables = [torch.stack(a, dim=1).cpu().numpy(), torch.stack(b, dim=1).cpu().numpy()]
        if probe is not None:
            tables.append(torch.stack(h, dim=1).cpu().numpy())
        depths.append(tables)
    return [np.concatenate(t) for t in zip(*depths, strict=True)]


def teacher_copy_counts(tables, data, db):
    result = {}
    for name, pred in zip(("full", "short"), tables[:2], strict=True):
        counts = Counter(classify_value(int(pred[j,pos]), desired, stored)
                         for j, pos, _, _, desired, stored in copy_cases(data, db))
        result[name] = dict(counts)
    return result


def teacher_analysis(tables, data, cutoff, baseline, selected):
    full, short, score = tables
    ids, roles = data
    gold = ids[:, cap.PREFIX:]
    actual = score <= cutoff
    templ = roles != 6
    a, b = np.where(templ, short, full), np.where(actual, short, full)
    full_ok, short_ok = full == gold, short == gold
    feasible = np.all(full_ok | short_ok, axis=1)
    lo = np.max(np.where(short_ok & ~full_ok, score, -np.inf), axis=1)
    hi = np.min(np.where(full_ok & ~short_ok, score, np.inf), axis=1)
    valid = feasible & (lo < hi)
    assert np.count_nonzero(np.all(a == gold, axis=1)) == stats(baseline, data)["exact"]
    assert np.count_nonzero(np.all(b == gold, axis=1)) == stats(selected, data)["exact"]
    for i, (oracle, sel) in enumerate(zip(baseline, selected, strict=True)):
        for preds, replay in ((a, oracle), (b, sel)):
            y, r = replay
            at, _ = first(y, r, gold[i], roles[i])
            width = len(gold[i]) if at is None else min(at + 1, len(y), len(gold[i]))
            assert np.array_equal(preds[i,:width], y[:width]), (i, at)
    edges = np.unique(np.r_[-np.inf, lo[np.isfinite(lo) & valid]])
    counts = ((lo[valid,None] <= edges) & (edges < hi[valid,None])).sum(axis=0)
    best = int(counts.argmax())
    best_score = None if not np.isfinite(edges[best]) else float(edges[best])
    confusion = {}
    for name, mask in (("closed", roles == 6), ("copy", roles == 3),
                       ("format", (roles == 1) & (gold != cap.EOS)), ("eos", gold == cap.EOS)):
        confusion[name] = dict(short=int((actual & mask).sum()), deep=int((~actual & mask).sum()))
    return dict(token_oracle_exact=int(feasible.sum()), feasible_at_some_cutoff=int(valid.sum()),
                max_shared_cutoff_exact=int(counts[best]), best_cutoff=best_score,
                gold_prefix_routing=confusion, max_interval_on_test_is_diagnostic=True)


def paired_losses(base, selected, data, teachers):
    ids, weights = data
    full, short, score = teachers
    loss = Counter()
    wins = Counter()
    records = []
    retained = both_wrong = 0
    for j, ((p, pr), (s, sr), seq, roles) in enumerate(zip(base, selected, ids, weights, strict=True)):
        g = seq[cap.PREFIX:]
        a, ar = first(p, pr, g, roles)
        b, br = first(s, sr, g, roles)
        if a is None and b is None:
            retained += 1
        elif a is not None and b is not None:
            both_wrong += 1
        elif a is None:
            loss[br] += 1
            record = dict(case=j, first_error=b, error=br, wanted=int(g[b]), emitted=int(s[b]),
                          alternate=int(full[j,b] if sr[b] else short[j,b]), score=float(score[j,b]))
            assert record["alternate"] == record["wanted"], record
            records.append(record)
        else:
            wins[ar] += 1
    return dict(retained=retained, both_wrong=both_wrong, losses=dict(loss),
                gains=dict(wins), lost_cases=records)


def brief(rows):
    return {k: v for k, v in rows.items() if k != "fields"}


def main():
    torch.set_num_threads(1)
    dyn.configure(40000, "multicopy", SEED)
    db = cap.fact_table(40000, SEED)
    test = cases(db, "test")
    dev = cases(db, "dev")
    safe = net_at(SAFE_RUN)
    safe_reports = {}
    for name, opts in (("template", {"template": True}), ("full", {}), ("short", {"skipped": 15})):
        rows = roll(safe, test, **opts)
        safe_reports[name] = audit_copies(rows, test, db)
    fixed = net_at(FIXED_RUN)
    fixed_report = audit_copies(roll(fixed, test), test, db)
    safe_teachers = teacher_copy_counts(teacher_tables(safe, test), test, db)
    print("copy audit", json.dumps({k:brief(v) for k,v in safe_reports.items()}),
          "fixed36", brief(fixed_report), "gold-prefix", safe_teachers, flush=True)
    del safe, fixed

    net = net_at(BASE_RUN)
    probe = Probe(net.s.width).cuda().eval()
    probe.load_state_dict(load_file(str(BASE_RUN / "selector" / "probe.safetensors")))
    recorded = json.loads((BASE_RUN / "selector" / "report.json").read_text())
    bounds = recorded["calibration"]["thresholds"]
    control = roll(net, test, template=True)
    original = roll(net, test, probe=probe, cutoff=bounds["short0.8"])
    copied = stats(original, test)
    assert copied["exact"] == recorded["test/heldout"]["selector_short0.8"]["exact"]
    assert copied["first_errors"] == recorded["test/heldout"]["selector_short0.8"]["first_error_routes"]
    assert stats(control, test)["exact"] == recorded["test/heldout"]["template"]["exact"]
    tables = teacher_tables(net, test, probe)
    paired = paired_losses(control, original, test, tables)
    all_cuts = teacher_analysis(tables, test, bounds["short0.8"], control, original)
    print("paired", json.dumps({k:v for k,v in paired.items() if k!="lost_cases"}),
          "all cutoffs", json.dumps(all_cuts), flush=True)

    cutoffs = np.unique(np.r_[np.linspace(bounds["short0.8"], bounds["short0.84"], 17),
                              bounds["template_rate"], all_cuts["best_cutoff"]])
    results = []
    for cutoff in cutoffs:
        th = float(cutoff)
        d = stats(roll(net, dev, probe=probe, cutoff=th), dev)
        t = stats(roll(net, test, probe=probe, cutoff=th), test)
        results.append(dict(cutoff=th, dev=d, test=t))
        print(f"sweep {th:.6f} dev {d['exact']}/256 {d['short_fraction']:.3%} "
              f"test {t['exact']}/256 {t['short_fraction']:.3%}", flush=True)

    rescue = [r for r in results if .815 <= r["dev"]["short_fraction"] <= .825]
    locked = max(rescue, key=lambda r:(r["dev"]["exact"], r["dev"]["short_fraction"])) if rescue else None
    write_json(Path(sys.argv[1]), dict(seed=SEED, device=torch.cuda.get_device_name(),
               safe_copy=safe_reports, fixed36_copy=fixed_report, safe_teacher_copy=safe_teachers,
               paired=paired, recorded_online=copied, all_cutoff_diagnostic=all_cuts,
               sweep=results, dev_locked_81p5_to_82p5=locked))
    print("saved", sys.argv[1], flush=True)


if __name__ == "__main__":
    main()
