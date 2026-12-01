"""Measure the part of the token supervision that changes when the frozen teacher is reassigned."""

from collections import defaultdict

import torch
from safetensors.torch import load_file

from writer_alignment import WriterWeights
from writer_followup import read, route, save
from writer_kv23 import W8
from writer_placement import load
from writer_task_policy import DESIGN, LEARNED, ROOT, sha


@torch.inference_mode()
def main():
    model, _ = load()
    spec = read(DESIGN)
    dataset = ROOT / "train.json"
    assert sha(dataset) == spec["train_sha256"]
    weights = WriterWeights(model.model.language_model.layers, spec["banks"])
    base = {
        k: m.weight[first:].clone() for k, (m, first) in weights.projections.items()
    }
    trained = {}
    digests = {}
    for arm in LEARNED:
        file = ROOT / (arm + ".safetensors")
        digests[arm] = sha(file)
        assert digests[arm] == read(ROOT / (arm + "-train.json"))["checkpoint_sha256"]
        raw = load_file(str(file), device=str(model.device))
        trained[arm] = {k: raw["weights." + k] for k in base}

    def set_weights(state):
        for k, (m, first) in weights.projections.items():
            m.weight[first:].copy_(state[k])

    def distribution(args, sources):
        with route(model, sources, 24):
            return model(**args).logits[0].float().log_softmax(-1)

    rows = []
    for row in read(dataset):
        if row["kind"] == "c4":
            continue
        seq = torch.tensor([row["ids"]], device=model.device)
        pos = torch.tensor(row["positions"], device=model.device)
        targets = seq[0, pos + 1]
        args = {"input_ids": seq[:, :-1], "logits_to_keep": pos, "use_cache": False}
        own = distribution(args, W8)
        native = distribution(args, ())
        p, q = own.exp(), native.exp()
        flip = own.argmax(-1) != native.argmax(-1)
        true_teacher = row["kind"] == "preserve-w8"
        shuffled_teacher = row["shuffled_w8"]
        rec = {
            "id": row["id"],
            "kind": row["kind"],
            "n": len(pos),
            "flips": int(flip.sum()),
            "tv_sum": float((p - q).abs().sum() * 0.5),
            "w8_hits": int((own.argmax(-1) == targets).sum()),
            "native_hits": int((native.argmax(-1) == targets).sum()),
            "conditional_w8": true_teacher,
            "shuffled_w8": shuffled_teacher,
        }
        if true_teacher != shuffled_teacher:
            fit = {}
            for arm in LEARNED:
                set_weights(trained[arm])
                pred = distribution(args, W8)
                fit[arm] = {
                    "kl_to_conditional_target": float(
                        (p * (own - pred)).sum()
                        if true_teacher
                        else (q * (native - pred)).sum()
                    ),
                    "kl_to_shuffled_target": float(
                        (p * (own - pred)).sum()
                        if shuffled_teacher
                        else (q * (native - pred)).sum()
                    ),
                }
            set_weights(base)
            rec["fitted"] = fit
        rows.append(rec)
    groups = defaultdict(list)
    for r in rows:
        groups["all-math"].append(r)
        groups[r["kind"]].append(r)
        if r["conditional_w8"] != r["shuffled_w8"]:
            groups["teachers-differ"].append(r)
            groups[
                "differ-conditional-" + ("w8" if r["conditional_w8"] else "native")
            ].append(r)
    summaries = {}
    for k, rr in groups.items():
        n = sum(r["n"] for r in rr)
        summaries[k] = {
            "questions": len(rr),
            "positions": n,
            "teacher_top1_disagreements": sum(r["flips"] for r in rr),
            "mean_teacher_tv": sum(r["tv_sum"] for r in rr) / n,
            "w8_target_hits": sum(r["w8_hits"] for r in rr),
            "native_target_hits": sum(r["native_hits"] for r in rr),
        }
        if all("fitted" in r for r in rr):
            summaries[k]["fit"] = {
                a: {
                    ref: sum(r["fitted"][a][ref] for r in rr) / n
                    for ref in ("kl_to_conditional_target", "kl_to_shuffled_target")
                }
                for a in LEARNED
            }
    assert len(rows) == 384 and summaries["teachers-differ"]["questions"] == 54
    save(
        ROOT / "training-signal.json",
        {
            "checkpoint_sha256": digests,
            "training_sha256": sha(dataset),
            "summary": summaries,
            "rows": rows,
            "scope": "Exact matched math training positions, no held-out examples. For teacher KL at temperature one the difference between the two per-position logit gradients is the difference of teacher probabilities. TV is half the L1 difference. Since the hard-token term is shared it cancels in this contrast. Fitted target KL evaluated only on the 54 teacher-disagreement questions.",
        },
    )


if __name__ == "__main__":
    main()
