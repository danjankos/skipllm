"""Native layer-23 KV intervention and matched Writer adaptation in full-depth W8."""

import argparse
import fcntl
import random
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

import writer_bridge
from writer_followup import LAYOUTS, generate, greedy_decode, read, route, save
from writer_followup import RUN as PRIOR
from writer_placement import MODEL, aggregate, chat_ids, data, load, metrics
from writer_result import paired
from writer_trial import conditional

RUN = Path("results/writer-kv23")
W8 = LAYOUTS["W8"]


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    old = read(PRIOR / "design.json")["panels"]
    prev = data()
    exclude = {r["id"] for r in prev["math"] + old["test"]}
    for name in ("study", "fresh-study"):
        for key, value in read(Path(f"results/three-cycles/{name}.json")).items():
            if key == "ids" or key.endswith("_ids"):
                exclude.update(map(int, value))
    rows = pq.read_table(
        next(Path("../moetodense/data/gsm8k/main").glob("test-*.parquet"))
    ).to_pylist()
    from depth_study import read_rows

    train = read_rows(
        Path(
            read(Path("results/front-three/data.json"))["sources"]["gsm8k_train"][
                "path"
            ]
        )
    )
    seen = {rows[i]["question"].strip() for i in exclude}
    seen.update(r["question"].strip() for r in old["val"])
    seen.update(
        train[r["id"]]["question"].strip()
        for r in prev["train"]
        if r["source"] == "gsm8k-train"
    )
    rng = random.Random(27112723)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    final, gold = [], {}
    for i in rng.sample(range(len(rows)), len(rows)):
        question = rows[i]["question"].strip()
        if i in exclude or question in seen:
            continue
        seen.add(question)
        slot = len(final) * 13 % 32
        final.append(
            {
                "id": i,
                "question": question,
                "ids": chat_ids(tok, question),
                "site": "local" if slot < 16 else "x570" if slot == 31 else "diamond",
            }
        )
        gold[str(i)] = rows[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if len(final) == 192:
            break
    assert len(final) == 192
    design = {
        "diagnostic": old["test"],
        "confirm": final,
        "seed": 27112723,
        "sources": W8,
        "depth": 24,
        "gate": "Use the previous 96 questions only to diagnose the single-bank intervention. A clear paired text improvement without clear adverse math evidence warrants the two small fixed-data pilots. Defer expansion if benefit is small on both.",
        "training": "Two arms, final 768th update; original E8 ordering and 108100 positions, KL(native || actual W8), all Readers frozen. No tuning on confirmation questions.",
        "evaluation": "192 new GSM8K test questions for W8, target23, multi; one GPU family per question across arms. Greedy max_new_tokens=1024. Blind final-answer recovery, paired gains/losses and lengths.",
    }
    path = RUN / "design.json"
    if path.exists() and read(path) != {**design, "sources": list(W8)}:
        raise ValueError("Study design changed")
    save(path, design)
    save(RUN / "gold.json", gold)


@contextmanager
def substitute(model, kv, component):
    if component not in ("kv", "k", "v"):
        raise ValueError(component)
    original = writer_bridge.read
    last = model.model.language_model.layers[23]

    def read_bank(layer, hidden, bank, embeddings, mask):
        if layer is last:
            bank = (
                kv[0] if "k" in component else bank[0],
                kv[1] if "v" in component else bank[1],
            )
        return original(layer, hidden, bank, embeddings, mask)

    with patch.object(writer_bridge, "read", read_bank):
        yield


def teacher_step(model, ids, cache=None):
    out = conditional(model, ids, cache)
    layer = out.past_key_values.layers[23]
    return out, (layer.keys, layer.values)


@torch.inference_mode()
def check(model):
    layers = model.model.language_model.layers
    seq = torch.tensor([data()["test"][0]["ids"]], device=model.device)
    normal = student = teacher = replay = None
    differ = False
    checked = []
    for ids in (seq[:, :40], seq[:, 40:41], seq[:, 41:42]):
        ref, kv = teacher_step(model, ids, teacher)
        teacher = ref.past_key_values
        native = conditional(model, ids, replay)
        replay = native.past_key_values
        assert torch.equal(ref.logits, native.logits)
        q = []
        with layers[23].self_attn.q_proj.register_forward_pre_hook(
            lambda m, args, q=q: q.append(args[0].clone())
        ):
            with route(model, W8, 24):
                base = conditional(model, ids, normal)
            with route(model, W8, 24), substitute(model, kv, "kv"):
                changed = conditional(model, ids, student)
        normal, student = base.past_key_values, changed.past_key_values
        assert (
            writer_bridge.compare_cache(normal, student)
            and len(q) == 2
            and torch.equal(*q)
        )
        differ |= not torch.equal(base.logits, changed.logits)
        checked.append(ids.shape[-1])
    assert differ
    return {
        "gpu": torch.cuda.get_device_name(),
        "lengths": checked,
        "student_persistent_caches_and_q_input_exact": True,
        "teacher_replay_exact": True,
        "intervention_changes_logits": True,
    }


def oracle_generate(model, tok, row):
    teacher = None

    def step(ids, student):
        nonlocal teacher
        ref, kv = teacher_step(model, ids, teacher)
        teacher = ref.past_key_values
        with route(model, W8, 24), substitute(model, kv, "kv"):
            return conditional(model, ids, student)

    return greedy_decode(model, tok, row, step)


def worker(site, split, arm):
    design = RUN / "design.json"
    if split in ("math-transfer", "count-order"):
        design = RUN / (split + "-design.json")
        if arm not in ("W0", "W8"):
            raise ValueError(arm)
    count_phase_study = split in ("count-select", "count-phase")
    mixed_phase = split == "phase-dev" or (
        count_phase_study and arm in ("native-prompt", "native-decode")
    )
    if count_phase_study:
        design = RUN / (split + "-design.json")
        if arm not in read(design)["arms"]:
            raise ValueError(arm)
    if split == "bank-recovery":
        design = RUN / "bank-recovery-design.json"
    if split == "gdn-placement":
        design = RUN / "gdn-placement-design.json"
    if split == "gdn-components":
        design = RUN / "gdn-component-design.json"
    if split == "coverage-dev":
        design = RUN / "coverage-design.json"
        if arm not in read(design)["arms"]:
            raise ValueError(arm)
    if split in ("retention-dev", "retention-long"):
        design = RUN / "retention-design.json"
        if arm not in ("W0", "W8", "target23"):
            raise ValueError("Unknown replication arm")
    if split in ("ffnsource-repl", "ffnsource-long"):
        design = RUN / "retention-design.json"
        if arm != "ffn19-full":
            raise ValueError("Frozen FFN-first replication runs only the full reader")
    if split.startswith("component-"):
        design = RUN / "component-design.json"
        if split == "component-test" and (
            arm not in ("v23", "W8")
            or not read(RUN / "component-gate.json")["open_test"]
        ):
            raise ValueError("Confirmation requires the locked V-only comparison")
    panel = {
        "joint-dev": "confirm",
        "native-dev": "confirm",
        "retention-long": "retention-dev",
        "ffnsource-repl": "retention-dev",
        "ffnsource-long": "retention-dev",
        "phase-dev": "confirm",
        "value-math": "diagnostic",
        "sublayer-dev": "diagnostic",
        "ffnsource-dev": "diagnostic",
    }.get(split, split)
    if split == "native-dev" and arm != "W0":
        raise ValueError("The native development control runs W0 only")
    model, tok = load()
    metadata = {}
    if split == "gdn-components":
        from writer_gdn_component_study import SELECTED, SOURCES
        from writer_gdn_component_study import generate as generate_components

        if arm not in SOURCES:
            raise ValueError(arm)
        selected_bank = read(SELECTED)["bank"]
    elif split in ("bank-recovery", "gdn-placement"):
        from writer_bank_recovery import generate_mapped

        maps = read(design)["maps" if split == "gdn-placement" else "sources"]
        if arm == "W8" or arm not in maps:
            raise ValueError(arm)
        bank_sources = {int(i): entry for i, entry in maps[arm].items()}
    elif split == "joint-dev":
        from writer_kv23_train import install_joint_component

        metadata["joint_checkpoint_sha256"] = install_joint_component(model, arm)
    elif mixed_phase:
        from writer_phase import audit as audit_phase
        from writer_phase import generate as generate_phase

        metadata["phase_checks"] = audit_phase(model, arm)
    elif split in ("ffnsource-dev", "ffnsource-repl", "ffnsource-long"):
        from writer_ffn_source import ARMS as FFN_ARMS
        from writer_ffn_source import check as check_ffn
        from writer_ffn_source import generate as generate_ffn

        if arm not in FFN_ARMS:
            raise ValueError(arm)
        metadata["ffnsource_checks"] = check_ffn(model)
    elif split == "sublayer-dev":
        from writer_sublayer import ARMS as MID_ARMS
        from writer_sublayer import check as check_mid
        from writer_sublayer import generate as generate_mid

        if arm not in MID_ARMS:
            raise ValueError(arm)
        metadata["sublayer_checks"] = check_mid(model)
    elif split == "value-math":
        from writer_value_math import ARMS, audit, generate_path

        if arm not in ARMS:
            raise ValueError(arm)
        audit(model)
    elif split == "diagnostic":
        assert arm == "oracle"
        save(RUN / f"check-{site}.json", check(model))
    elif arm in ("target23", "multi", "k23", "v23", "early-targets", "spread-targets"):
        from writer_kv23_train import install

        install(model, arm)
        if split == "coverage-dev":
            import hashlib

            metadata["writer_sha256"] = hashlib.sha256(
                (RUN / arm / "writer.safetensors").read_bytes()
            ).hexdigest()
    elif arm != "W8" and not (
        arm == "W0"
        and split
        in (
            "native-dev",
            "retention-dev",
            "retention-long",
            "coverage-dev",
            "math-transfer",
            "count-order",
            "count-select",
            "count-phase",
        )
    ):
        raise ValueError(arm)
    for row in read(design)[panel]:
        if row["site"] != site:
            continue
        generation = (
            {"max_new_tokens": 2048}
            if split
            in (
                "coverage-dev",
                "math-transfer",
                "count-order",
                "count-select",
                "count-phase",
            )
            else {}
        )
        if split in ("retention-long", "ffnsource-long"):
            short_split = (
                "ffnsource-repl" if split == "ffnsource-long" else "retention-dev"
            )
            earlier = read(RUN / short_split / arm / f"{row['id']}.json")
            if earlier["eos"]:
                continue
            assert earlier["steps"] == 1024 and earlier["site"] == site
            generation = {
                "max_new_tokens": 2048,
                "expected_prefix": (1024, earlier["generated_ids_sha256"]),
            }
        path = RUN / split / arm / f"{row['id']}.json"
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        claim = path.with_suffix(".claim")
        with claim.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                if split == "gdn-components":
                    v = generate_components(model, tok, row, arm, selected_bank)
                elif split in ("bank-recovery", "gdn-placement"):
                    v = generate_mapped(model, tok, row, bank_sources)
                elif mixed_phase:
                    v = generate_phase(model, tok, row, arm, **generation)
                elif split in ("ffnsource-dev", "ffnsource-repl", "ffnsource-long"):
                    v = generate_ffn(model, tok, row, arm, **generation)
                elif split == "sublayer-dev":
                    v = generate_mid(model, tok, row, arm)
                elif split == "value-math":
                    v = generate_path(model, tok, row, arm)
                elif arm == "oracle":
                    v = oracle_generate(model, tok, row)
                else:
                    v = generate(
                        model, tok, row, "W0" if arm == "W0" else "W8", **generation
                    )
                save(
                    path,
                    {
                        **v,
                        **metadata,
                        "arm": arm,
                        "depth": 24,
                        "sources": v.get("sources", W8),
                        "site": site,
                    },
                )
            claim.unlink(missing_ok=True)


@torch.inference_mode()
def text_grid(components):
    model, _ = load()
    checked = check(model)
    measured = {arm: [] for arm in components}
    for r in data()["test"][32:]:
        seq = torch.tensor([r["ids"]], device=model.device)
        ids = seq[:, :-1]
        ref, kv = teacher_step(model, ids)
        for arm in components:
            with route(model, W8, 24):
                if arm == "W8":
                    out = conditional(model, ids)
                else:
                    with substitute(model, kv, arm):
                        out = conditional(model, ids)
            measured[arm].append(
                {"id": r["id"], **metrics(out.logits, ref.logits, seq[:, 1:])}
            )
    baseline = (
        measured["W8"] if "W8" in measured else read(RUN / "text-kv.json")["rows"]["W8"]
    )
    save(
        RUN / ("text-kv.json" if "kv" in components else "text-components.json"),
        {
            "check": checked,
            "rows": measured,
            "summary": {a: aggregate(v) for a, v in measured.items()},
            "paired_vs_W8": {
                a: paired(v, baseline) for a, v in measured.items() if a != "W8"
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "text", "components", "worker"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "worker":
        worker(*a.args)
    else:
        text_grid(("W8", "kv") if a.action == "text" else ("k", "v"))
