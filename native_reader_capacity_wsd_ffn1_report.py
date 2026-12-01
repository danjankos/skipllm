"""Read the 12.8 Mbit FFN=1d runs: 1/sqrt curves, WSD stable curves and their annealed forks.

Prints dev recall and recovered bits per milestone; for each WSD fork, the pre-anneal stable
reading at the fork point, the annealed reading 40 exposures later, and updates used.
Writes results/native-reader/capacity/ffn1-n40000-wsd.json.
"""
import json
import os
from pathlib import Path

BASE = Path(os.environ.get("WSD_BASE", "results/native-reader/capacity/d192-n40000-s147"))
PARAMS = {"static26": 6068160, "full36": 8099520}
NOMINAL = 40000*320


def curve(d):
    path = d/"curve.jsonl"
    if not path.exists():
        return {}
    return {r["exposure"]: r for r in map(json.loads, open(path))}


def row(r, arm):
    s = r["dev"]["single"]
    t = r.get("test", {}).get("single", {}).get("correct")
    return dict(exposure=r["exposure"], updates=r["updates"], dev=s["correct"], bits=s["recovered_bits"],
                bits_per_param=s["recovered_bits"]/PARAMS[arm], table=s["recovered_bits"]/NOMINAL, test=t)


def main():
    out = {}
    for recipe in ("ref", "split"):
        for arm in ("static26", "full36"):
            sqrt = curve(BASE/f"ffn1-{recipe}"/arm)
            stable = curve(BASE/f"ffn1-{recipe}-wsdstable"/arm)
            forks = {f: curve(BASE/f"ffn1-{recipe}-wsdfork{f}"/arm) for f in (300, 600)}
            key = f"{arm}-{recipe}"
            entry = dict(sqrt=[row(r, arm) for e, r in sorted(sqrt.items()) if e >= 100],
                         stable=[row(r, arm) for e, r in sorted(stable.items()) if e >= 100], annealed={})
            for f, c in forks.items():
                if f+40 in c and f in stable:
                    entry["annealed"][f] = dict(before=row(stable[f], arm), after=row(c[f+40], arm))
            if 1040 in stable and 1000 in stable:
                entry["annealed"][1000] = dict(before=row(stable[1000], arm), after=row(stable[1040], arm))
            out[key] = entry
            print(f"== {key}")
            for name in ("sqrt", "stable"):
                pts = {r["exposure"]: r for r in entry[name]}
                shown = [e for e in (300, 500, 600, 800, 1000, 1040) if e in pts]
                if shown:
                    print(f"  {name:6} " + " ".join(
                        f"{e}:{pts[e]['dev']}/{pts[e]['bits']/1e6:.2f}M" for e in shown))
            for f, a in sorted(entry["annealed"].items()):
                b, c = a["before"], a["after"]
                print(f"  anneal@{f}: {b['dev']} -> {c['dev']} dev, {b['bits']/1e6:.2f}M -> {c['bits']/1e6:.2f}M bits,"
                      f" {c['bits_per_param']:.3f} b/p, table {c['table']:.3f}, updates {c['updates']:,}"
                      + (f", test {c['test']}" if c['test'] is not None else ""))
    (BASE.parent/"ffn1-n40000-wsd.json").write_text(json.dumps(out, indent=1)+"\n")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
