"""Compare paired phase outcomes where first generated token IDs are equal."""

from writer_count_select import ARMS
from writer_followup import read, save
from writer_followup_score import math_pair
from writer_kv23 import RUN


def run():
    summary = {}
    for split in ("count-select", "count-phase"):
        panel = read(RUN / (split + "-design.json"))[split]
        scores = read(RUN / (split + "-scores.json"))
        equal = {}
        for site in ("local", "diamond", "x570"):
            raw = read(RUN / f"{split}-prefill-{site}.json")
            expected = {q["id"] for q in panel if q["site"] == site}
            assert (
                len(raw["rows"]) == len(expected)
                and {r["id"] for r in raw["rows"]} == expected
            )
            assert {"local": "4090", "diamond": "MI250", "x570": "9700"}[site] in raw[
                "gpu"
            ]
            equal.update({r["id"]: r["W0"] == r["W8"] for r in raw["rows"]})
        if split == "count-select":
            both = {}
            for q in panel:
                key = q["inventory"]
                both[key] = both.get(key, True) and equal[q["id"]]
            matched = both
            rows = scores["inventory_rows"]
        else:
            matched = equal
            rows = scores["rows"]
        groups = {}
        for ok in (True, False):
            ids = [str(i) for i, x in matched.items() if x == ok]
            if ids:
                groups["matched" if ok else "unmatched"] = {
                    "n": len(ids),
                    "correct": {
                        a: sum(rows[a][i]["correct"] for i in ids) for a in ARMS
                    },
                    "pairs": {
                        a + " vs " + b: math_pair(rows[a], rows[b], ids)
                        for a, b in (
                            ("native-decode", "W0"),
                            ("W8", "native-prompt"),
                            ("native-prompt", "W0"),
                            ("W8", "native-decode"),
                        )
                    },
                }
        summary[split] = {
            "n_prompts": len(equal),
            "same_first_token_prompts": sum(equal.values()),
            "groups": groups,
            "unit": "both category questions correct on the same inventory; matched if both prompts share the first token"
            if split == "count-select"
            else "individual source question",
        }
    save(RUN / "count-prefill-analysis.json", summary)


if __name__ == "__main__":
    run()
