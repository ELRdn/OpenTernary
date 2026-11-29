"""Train-only matched teacher-forced/generated context pilot with exact token budgets."""

from __future__ import annotations

import hashlib
import json
import random
import time
import unicodedata
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.catq_joint_runner import atomic_json
from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.global_ternary.math import coarse_teacher_distribution
from openternary.services.identity import snapshot_identity


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def grams(text: str) -> set[int]:
    value = normalized(text)[:1024]
    return {zlib.crc32(value[i : i + 5].encode()) for i in range(max(0, len(value) - 4))}


def token_schedule(lengths: list[int], budget: int, seed: int) -> list[int]:
    """Exact tokens with minimum squared deviation from uniform document repeats."""
    if not lengths or min(lengths) < 2 or sum(lengths) > budget:
        raise ValueError("invalid matched-token schedule")
    ideal = budget / sum(lengths)
    order = list(range(len(lengths)))
    random.Random(seed).shuffle(order)
    states: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for index in order:
        length = lengths[index]
        next_states: dict[int, tuple[float, list[int]]] = {}
        for total, (cost, counts) in states.items():
            for count in range(1, min(budget // length, int(ideal) + 9) + 1):
                new_total = total + count * length
                if new_total > budget:
                    break
                new_cost = cost + (count - ideal) ** 2
                previous = next_states.get(new_total)
                if previous is None or new_cost < previous[0]:
                    next_states[new_total] = (new_cost, [*counts, count])
        states = next_states
    if budget not in states:
        raise ValueError("registered token budget is not attainable with bounded balanced repeats")
    schedule = [index for index, count in zip(order, states[budget][1], strict=True) for _ in range(count)]
    random.Random(seed).shuffle(schedule)
    assert sum(lengths[i] for i in schedule) == budget
    return schedule


def _evaluation_material(spec: dict[str, Any], data: dict[str, Any]) -> list[tuple[str, str]]:
    material = [(row.get("id", row["document_id"]), row["text"]) for row in data["dev"]]
    # Only opened evaluation files. Never read the sealed final dataset.
    paths = [Path(spec["evaluation"]["dev"]["path"])]
    paths.extend(Path("data/quality") / f"gemma4-e2b-quality-v{v}.json" for v in range(1, 6))
    for path in paths:
        content = json.loads(path.read_text(encoding="utf-8"))
        for rows in content["splits"].values():
            material.extend((row["id"], row["text"]) for row in rows)
        for rows in content["instruction_cases"].values():
            material.extend((row["id"], row["prompt"]) for row in rows)
    return material


def build_completion_pair(*, spec: dict[str, Any], root: Path) -> dict[str, Any]:
    if root.exists():
        raise FileExistsError(root)
    root.mkdir()
    source = Path(spec["source"])
    data_path = Path(spec["global_data"])
    data = json.loads(data_path.read_text(encoding="utf-8"))
    settings = spec["experiments"]["data_ablation"]
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={
            "model.id": str(source),
            "device": "cuda",
            "dtype": "bf16",
            "seed": 42,
        },
    )
    processor = load_processor(cfg, source)
    old_material = _evaluation_material(spec, data)
    excluded_ids = {row["document_id"] for row in data["dev"]} | {item[0] for item in old_material}
    excluded_hash = {hashlib.sha256(normalized(text).encode()).hexdigest() for _, text in old_material}
    excluded_grams = [(name, grams(text)) for name, text in old_material]

    def audit(text: str, row: dict[str, Any]) -> dict[str, Any]:
        digest = hashlib.sha256(normalized(text).encode()).hexdigest()
        current = grams(text)
        matches = []
        for name, other in excluded_grams:
            if current and other and min(len(current), len(other)) / max(len(current), len(other)) >= 0.82:
                overlap = len(current & other)
                score = overlap / len(current | other)
                if score >= 0.82:
                    matches.append({"id": name, "jaccard": score})
        return {
            "normalized_sha256": digest,
            "exact_text_match": digest in excluded_hash,
            "id_match": row["id"] in excluded_ids or row["document_id"] in excluded_ids,
            "near_matches": matches,
        }

    rejected_parents = []
    selected = []
    for language, kind in (("en", "text"), ("ja", "text"), ("en", "qa"), ("ja", "qa")):
        eligible = []
        for row in sorted(data["train"], key=lambda row: row["document_id"]):
            if (row["language"], row["kind"]) != (language, kind):
                continue
            if kind == "text":
                complete = processor.tokenizer(row["text"], return_tensors="pt")["input_ids"][0]
                if len(complete) < 192:
                    continue
                prompt, control = complete[:128], complete[:192]
            else:
                user = {"role": "user", "content": row["text"]}
                prompt = processor.apply_chat_template(
                    [user],
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    enable_thinking=False,
                )["input_ids"][0]
                control = processor.apply_chat_template(
                    [user, {"role": "assistant", "content": row["answer"]}],
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=False,
                    enable_thinking=False,
                )["input_ids"][0]
                if not 1 < len(prompt) <= 192 or not len(prompt) < len(control) <= 256:
                    continue
                if not torch.equal(control[: len(prompt)], prompt):
                    raise ValueError("chat prefix mismatch")
            row = {**row, "id": row.get("id", row["document_id"])}
            passage = row["text"]
            if "Passage: " in passage:
                passage = passage.split("Passage: ", 1)[1].split("\nQuestion:", 1)[0]
            elif "文章: " in passage:
                passage = passage.split("文章: ", 1)[1].split("\n質問:", 1)[0]
            checks = [audit(row["text"], row), audit(passage, row)]
            if any(check["exact_text_match"] or check["id_match"] or check["near_matches"] for check in checks):
                rejected_parents.append({"document_id": row["document_id"], "checks": checks})
                continue
            eligible.append((row, prompt, control))
            if len(eligible) == 8:
                break
        if len(eligible) != 8:
            raise ValueError(f"not enough registered train examples: {language}:{kind}")
        selected.extend(eligible)
    if len({row["document_id"] for row, _, _ in selected}) != 32:
        raise ValueError("parent document reuse in selected calibration data")
    preaudit = []
    for row, _, _ in selected:
        text = row["text"]
        passage = text
        if "Passage: " in text:
            passage = text.split("Passage: ", 1)[1].split("\nQuestion:", 1)[0]
        elif "文章: " in text:
            passage = text.split("文章: ", 1)[1].split("\n質問:", 1)[0]
        preaudit.append(
            {
                "row_id": row["id"],
                "document_id": row["document_id"],
                "body": audit(text, row),
                "parent_passage": audit(passage, row),
            }
        )
    atomic_json(
        root / "DATA_PREAUDIT.json",
        {
            "checks": preaudit,
            "rejected_parents_before_generation": rejected_parents,
            "final_test_opened": False,
            "method": "NFKC exact hash and exhaustive first1024 character5gram Jaccard>=0.82 against opened data",
            "sealed_parent_split_evidence": sha256_file(data_path.parent / "data_manifest.json"),
        },
    )
    if any(
        check["exact_text_match"] or check["id_match"] or check["near_matches"]
        for item in preaudit
        for check in (item["body"], item["parent_passage"])
    ):
        raise ValueError("train source overlaps evaluation material")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    manifests: dict[str, Any] = {}
    for arm in ("control", "generated"):
        (root / arm).mkdir()
        manifests[arm] = {
            "status": "IN_PROGRESS",
            "source_identity": snapshot_identity(source),
            "temperature": 2.0,
            "top_k": 64,
            "attention": "eager",
            "teacher_dtype": "bfloat16",
            "entries": {"train": [], "dev": []},
            "arm": arm,
            "data_sha256": sha256_file(data_path),
            "thinking": False,
            "generated_answers_are_ground_truth": False,
        }
    rows = []
    started = time.monotonic()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    with torch.no_grad():
        for index, (row, prompt, control) in enumerate(selected):
            ids = prompt.unsqueeze(0).to("cuda:0")
            generated = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=64,
                use_cache=True,
            )[0].cpu()
            if not torch.equal(generated[: len(prompt)], prompt) or not len(prompt) < len(generated) <= 256:
                raise ValueError("generated prefix or length contract mismatch")
            completion = generated[len(prompt) :]
            body = processor.tokenizer.decode(generated, skip_special_tokens=False)
            overlap = audit(body, row)
            completion_audit = audit(processor.tokenizer.decode(completion, skip_special_tokens=True), row)
            rows.append(
                {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "language": row["language"],
                    "kind": row["kind"],
                    "prompt_token_ids": prompt.tolist(),
                    "generated_token_ids": completion.tolist(),
                    "control_token_ids": control.tolist(),
                    "generated_tokens": len(completion),
                    "emitted_eos": int(completion[-1]) in eos_ids,
                    "generated_text": body,
                    "generated_audit": overlap,
                    "completion_audit": completion_audit,
                    "teacher_correctness": "not scored; behavior target only",
                }
            )
            if any(
                check["exact_text_match"] or check["id_match"] or check["near_matches"]
                for check in (overlap, completion_audit)
            ):
                atomic_json(root / "GENERATION_OVERLAP_FAILURE.json", {"rows": rows})
                raise ValueError("generated calibration context overlaps opened evaluation material")
            for arm, sequence in (("control", control), ("generated", generated)):
                logits = model(
                    input_ids=sequence.unsqueeze(0).to("cuda:0"),
                    attention_mask=torch.ones_like(sequence).unsqueeze(0).to("cuda:0"),
                    use_cache=False,
                ).logits
                top_ids, probs, tail = coarse_teacher_distribution(logits, 64, 2)
                mask = torch.zeros(len(sequence), dtype=torch.int8)
                mask[len(prompt) - 1 : -1] = 1
                filename = f"train-{index:02d}.safetensors"
                shard = root / arm / filename
                save_file(
                    {
                        "input_ids": sequence.to(torch.int32).contiguous(),
                        "attention_mask": torch.ones(len(sequence), dtype=torch.int8),
                        "loss_mask": mask,
                        "position_ids": torch.arange(len(sequence), dtype=torch.int32),
                        "teacher_top_ids": top_ids[0].cpu().to(torch.int32).contiguous(),
                        "teacher_top_probs": probs[0].cpu().float().contiguous(),
                        "teacher_tail_prob": tail[0].cpu().float().contiguous(),
                    },
                    str(shard),
                )
                manifests[arm]["entries"]["train"].append(
                    {
                        "file": filename,
                        "sha256": sha256_file(shard),
                        "document_id": row["document_id"],
                        "row_id": row["id"],
                        "language": row["language"],
                        "kind": row["kind"],
                        "input_tokens": len(sequence),
                        "scored_tokens": int(mask.sum()),
                    }
                )
                del logits, top_ids, probs, tail
            atomic_json(root / "generated_rows.json", {"rows": rows, "final_test_opened": False})
            print(
                json.dumps(
                    {
                        "generated_rows": index + 1,
                        "generated_tokens": len(completion),
                        "emitted_eos": rows[-1]["emitted_eos"],
                    }
                ),
                flush=True,
            )
    for arm, manifest in manifests.items():
        entries = manifest["entries"]["train"]
        orders = []
        for start in range(0, 32, 8):
            local = token_schedule(
                [row["input_tokens"] for row in entries[start : start + 8]], settings["tokens_per_stratum_per_arm"], 42
            )
            orders.append([start + index for index in local])
        schedule = [order[i] for i in range(max(map(len, orders))) for order in orders if i < len(order)]
        manifest.update(
            status="COMPLETE",
            row_order=schedule,
            actual_nonpad_tokens=sum(entries[i]["input_tokens"] for i in schedule),
            sequence_repetitions=dict(Counter(schedule)),
            mean_unique_sequence_length=sum(e["input_tokens"] for e in entries) / len(entries),
        )
        if manifest["actual_nonpad_tokens"] != settings["total_tokens_per_arm"] or len(schedule) > 1024:
            raise ValueError("matched token budget violated")
        atomic_json(root / arm / "manifest.json", manifest)
    result = {
        "status": "COMPLETE_MATCHED_TRAIN_ONLY_CACHE",
        "rows": 32,
        "teacher_generated_tokens": sum(row["generated_tokens"] for row in rows),
        "eos_rate": sum(row["emitted_eos"] for row in rows) / len(rows),
        "arms": {
            arm: {"updates": len(m["row_order"]), "nonpad_tokens": m["actual_nonpad_tokens"]}
            for arm, m in manifests.items()
        },
        "elapsed_seconds": time.monotonic() - started,
        "final_test_opened": False,
        "builder_sha256": sha256_file(Path(__file__)),
        "limitations": "32 train parents; fixed mixture; raw generations including emitted EOS preserved; output is behavior target, not ground truth; approximate text similarity cannot rule out all semantic overlap",
    }
    atomic_json(root / "report.json", result)
    return result
