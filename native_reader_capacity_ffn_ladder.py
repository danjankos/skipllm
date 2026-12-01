"""Tabulate every FFN=1d capacity run: dev recall and recovered bits per milestone, plus late-curve slopes.

Writes results/native-reader/capacity/ffn1-ladder-all.json. Read-only on run directories.
"""
import json
import os
from pathlib import Path

ROOT = Path("results/native-reader/capacity")
SHOW = (100, 200, 300, 500, 700, 900, 1000, 1100, 1200, 1300, 1400, 1500)


def load(d):
    curve = sorted({r["exposure"]: r for r in map(json.loads, open(d/"curve.jsonl"))}.values(),
                   key=lambda r: r["exposure"])
    return curve, json.loads((d/"design.json").read_text())


def main():
    runs = {}
    for setting in sorted(ROOT.glob("d192-n*-s*")):
        n, seed = setting.name.split("-")[1][1:], setting.name.split("-")[2][1:]
        for branch in ("ffn1-ref", "ffn1-split"):
            for arm in ("static26", "full36"):
                d = setting/branch/arm
                if not (d/"curve.jsonl").exists():
                    continue
                curve, design = load(d)
                nominal = int(n)*320
                xs = [r["exposure"] for r in curve]
                bits = [r["dev"]["single"]["recovered_bits"] for r in curve]
                correct = [r["dev"]["single"]["correct"] for r in curve]
                last = curve[-1]
                prev = max((i for i, x in enumerate(xs) if x <= last["exposure"]-200), default=None)
                slope = None if prev is None else (bits[-1]-bits[prev])/(xs[-1]-xs[prev])*100/nominal
                key = f"n{n}/s{seed}/{arm}-{branch[5:]}"
                runs[key] = dict(entities=int(n), seed=int(seed), arm=arm, recipe=branch[5:], params=design["params"],
                                 nominal_bits=nominal, exposures=xs, updates=[r["updates"] for r in curve],
                                 dev_correct=correct, recovered_bits=bits,
                                 final_exposure=xs[-1], final_test=last.get("test", {}).get("single", {}).get("correct"),
                                 final_table_fraction=bits[-1]/nominal, final_bits_per_param=bits[-1]/design["params"],
                                 late_gain_per100_of_table=slope)
                pts = dict(zip(xs, correct))
                print(f"{key:28} p={design['params']/1e6:4.2f}M | " + " ".join(f"{e}:{pts[e]}" for e in SHOW if e in pts)
                      + f" | table {bits[-1]/nominal:.3f} b/p {bits[-1]/design['params']:.3f}"
                      + (f" late+{slope*100:.2f}%/100" if slope is not None else "")
                      + (f" test {runs[key]['final_test']}" if runs[key]["final_test"] is not None else ""))
    (ROOT/"ffn1-ladder-all.json").write_text(json.dumps(runs, indent=1)+"\n")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
