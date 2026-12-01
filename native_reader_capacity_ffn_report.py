"""Summarise the FFN=1d capacity ladder (static26 ref vs full36 split, 1.6/3.2/6.4 Mbit)."""
import json
import os
from pathlib import Path

ROOT = Path("results/native-reader/capacity")
SIZES = (5000, 10000, 20000)
PAIRS = (("static26", "ref"), ("full36", "split"))
COUNT = 8192
SHOW = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800)


def main():
    runs = {}
    for n in SIZES:
        for arm, recipe in PAIRS:
            d = ROOT/f"d192-n{n}-s147"/f"ffn1-{recipe}"/arm
            if not (d/"curve.jsonl").exists():
                continue
            curve = sorted({r["exposure"]: r for r in map(json.loads, open(d/"curve.jsonl"))}.values(),
                           key=lambda r: r["exposure"])
            design = json.loads((d/"design.json").read_text())
            last = curve[-1]
            nominal = n*32*10
            runs[f"n{n}/{arm}-{recipe}"] = dict(
                entities=n, nominal_bits=nominal, arm=arm, recipe=recipe, params=design["params"],
                exposures=[r["exposure"] for r in curve],
                dev_correct=[r["dev"]["single"]["correct"] for r in curve],
                recovered_bits=[r["dev"]["single"]["recovered_bits"] for r in curve],
                final_exposure=last["exposure"],
                final_test_correct=last.get("test", {}).get("single", {}).get("correct"),
                final_bits_per_param=last["dev"]["single"]["recovered_bits"]/design["params"],
                final_fraction_of_table=last["dev"]["single"]["recovered_bits"]/nominal,
            )
            r = runs[f"n{n}/{arm}-{recipe}"]
            pts = dict(zip(r["exposures"], r["dev_correct"]))
            print(f"n{n:<6} {arm:8} {recipe:5} params {r['params']:>9,} | "
                  + " ".join(f"{e}:{pts[e]}" for e in SHOW if e in pts)
                  + f" | test {r['final_test_correct']} bits/param {r['final_bits_per_param']:.3f}"
                  f" table {r['final_fraction_of_table']:.3f}")
    (ROOT/"ffn1-ladder.json").write_text(json.dumps(dict(
        design=dict(width=192, ffn_hidden=192, reader_extra=32, seed=147, dev_count=COUNT,
                    recipes=dict(ref="batch 125, wd .02", split="2 updates per batch, wd .01")),
        runs=runs), indent=1) + "\n")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
