"""Generate bounded BF16 teacher replies from frozen repair prompts."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.global_ternary.contracts import sha256_file
from openternary.services.identity import snapshot_identity


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, required=True)
    parser.add_argument("--deadline-utc", type=str, required=True)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split["status"] != "FROZEN_BEFORE_TEACHER_GENERATION" or split["final_test_access_count"] != 0:
        raise ValueError("repair split is not frozen")
    rows = [(set_name, row) for set_name in ("train", "held") for row in split[set_name]]
    if not 0 < args.stop_after <= len(rows):
        raise ValueError("invalid stop-after")
    args.output.mkdir(exist_ok=True)
    identity_path = args.output / "identity.json"
    identity = {
        "source_identity": snapshot_identity(args.source),
        "split_sha256": sha256_file(args.split),
        "generation_config_sha256": sha256_file(args.source / "generation_config.json"),
        "attention": "eager", "dtype": "bfloat16", "thinking": False,
        "do_sample": False, "num_beams": 1, "max_new_tokens": 64,
        "max_train_length": 512, "gpu_memory_fraction_cap": 0.8,
        "exclusion_rule": "empty output excluded; all nonempty outputs retained with EOS/cap/repetition flags",
    }
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("teacher resume identity mismatch")
    else:
        write_json(identity_path, identity)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(config_path="configs/gemma4-e2b.yaml", cli_overrides={
        "model.id": str(args.source), "device": "cuda", "dtype": "bf16", "seed": 42,
    })
    processor = load_processor(cfg, args.source)
    model = load_model(cfg, args.source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    stop_ids = set(model.generation_config.eos_token_id)
    started = time.monotonic()
    for index, (set_name, row) in enumerate(rows[: args.stop_after]):
        if datetime.now(timezone.utc) >= deadline:
            raise TimeoutError("registered teacher generation deadline")
        output_path = args.output / f"reply-{index:04d}.json"
        if output_path.exists():
            prior = json.loads(output_path.read_text(encoding="utf-8"))
            if prior["prompt_input_ids_sha256"] != row["prompt_input_ids_sha256"] or prior["set"] != set_name:
                raise ValueError(f"teacher resume row mismatch: {index}")
            continue
        prompt = row["prompt_input_ids"]
        ids = torch.tensor(prompt, dtype=torch.long, device="cuda:0").unsqueeze(0)
        with torch.inference_mode():
            sequence = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=False, num_beams=1, max_new_tokens=64,
            )[0].tolist()
        if sequence[: len(prompt)] != prompt:
            raise ValueError(f"generation changed prompt prefix: {index}")
        completion = sequence[len(prompt) :]
        if len(sequence) > 512:
            raise ValueError(f"teacher sequence over max length: {index}")
        stop = bool(completion and completion[-1] in stop_ids)
        record = {
            "index": index, "set": set_name, "id": row["id"],
            "document_id": row["document_id"], "language": row["language"],
            "prompt_input_ids_sha256": row["prompt_input_ids_sha256"],
            "teacher_generated_token_ids": completion,
            "teacher_generated_text": processor.tokenizer.decode(completion, skip_special_tokens=True),
            "generated_tokens": len(completion),
            "emitted_stop": stop,
            "actual_stop_token_id": completion[-1] if stop else None,
            "censored_by_cap": len(completion) == 64 and not stop,
            "empty_excluded": len(completion) == 0,
            "input_tokens": len(sequence),
            "response_loss_positions": len(completion),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output_path, record)
        print(json.dumps({
            "index": index, "set": set_name, "generated_tokens": len(completion),
            "stop": stop, "elapsed_seconds": round(time.monotonic() - started, 3),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }), flush=True)


if __name__ == "__main__":
    main()
