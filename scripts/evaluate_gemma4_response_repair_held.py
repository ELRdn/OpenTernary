"""Evaluate frozen repair-held prompts with a saved hard 205-target bundle."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import install_bundle
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split["final_test_access_count"] != 0 or len(split["held"]) != 128 or not 1 <= args.limit <= 128:
        raise ValueError("held split contract changed")
    names = canonical_target_names(args.manifest, args.source)
    if len(names) != 205:
        raise ValueError("canonical target count changed")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(config_path="configs/gemma4-e2b.yaml", cli_overrides={
        "model.id": str(args.source), "device": "cuda", "dtype": "bf16", "seed": 42,
    })
    processor = load_processor(cfg, args.source)
    model = load_model(cfg, args.source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    installed = install_bundle(model, args.bundle, source=args.source, rotation_manifest=args.manifest)
    if len(installed) != 205:
        raise ValueError("incomplete bundle")
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    start = time.monotonic()
    cases = []
    for index, row in enumerate(split["held"][:args.limit]):
        record = json.loads((args.responses / f"reply-{512 + index:04d}.json").read_text(encoding="utf-8"))
        if record["id"] != row["id"] or record["set"] != "held":
            raise ValueError("held teacher record mismatch")
        prompt = torch.tensor(row["prompt_input_ids"], device="cuda:0").unsqueeze(0)
        with torch.inference_mode():
            generated = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                       do_sample=False, num_beams=1, max_new_tokens=64)[0]
        ids = generated[prompt.shape[-1]:].tolist()
        decoded = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        cases.append({
            "index": index, "id": row["id"], "language": row["language"],
            "student_generated_token_ids": ids,
            "teacher_token_ids_equal": ids == record["teacher_generated_token_ids"],
            "student_human_raw_exact": decoded == row["human_answer"],
            "teacher_human_raw_exact": record["teacher_generated_text"] == row["human_answer"],
            "student_actual_stop_observed": bool(ids and ids[-1] in stop_ids),
            "student_stop_token_id": ids[-1] if ids and ids[-1] in stop_ids else None,
            "student_cap_reached": len(ids) == 64,
        })
        if (index + 1) % 16 == 0:
            print(json.dumps({"evaluated": index + 1, "elapsed_seconds": time.monotonic() - start}), flush=True)
    report = {
        "status": "HELD_DIAGNOSTIC_NOT_FINAL_QUALITY",
        "split_sha256": sha256_file(args.split),
        "teacher_identity_sha256": sha256_file(args.responses / "identity.json"),
        "bundle_manifest_sha256": sha256_file(args.bundle / "manifest.json"),
        "stop_token_ids": sorted(stop_ids),
        "count": len(cases), "teacher_token_agreement": sum(c["teacher_token_ids_equal"] for c in cases),
        "student_human_raw_exact": sum(c["student_human_raw_exact"] for c in cases),
        "teacher_human_raw_exact": sum(c["teacher_human_raw_exact"] for c in cases),
        "student_actual_stop_observed": sum(c["student_actual_stop_observed"] for c in cases),
        "student_cap_reached": sum(c["student_cap_reached"] for c in cases),
        "elapsed_seconds": time.monotonic() - start,
        "final_test_access_count": 0, "cases": cases,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)


if __name__ == "__main__":
    main()
