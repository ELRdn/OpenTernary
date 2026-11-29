"""Combine frozen BOS PPL and full instruction evidence for a dev-only gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openternary.research.global_ternary.contracts import quality_gate, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-en", type=Path, required=True)
    parser.add_argument("--candidate-ja", type=Path, required=True)
    parser.add_argument("--candidate-quality", type=Path, required=True)
    parser.add_argument("--baseline-en", type=Path, required=True)
    parser.add_argument("--baseline-ja", type=Path, required=True)
    parser.add_argument("--baseline-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    paths = {
        "candidate_en": args.candidate_en,
        "candidate_ja": args.candidate_ja,
        "candidate_quality": args.candidate_quality,
        "baseline_en": args.baseline_en,
        "baseline_ja": args.baseline_ja,
        "baseline_quality": args.baseline_quality,
    }
    payloads = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items()}
    candidate_en, candidate_ja = payloads["candidate_en"], payloads["candidate_ja"]
    baseline_en, baseline_ja = payloads["baseline_en"], payloads["baseline_ja"]
    candidate_quality, baseline_quality = payloads["candidate_quality"], payloads["baseline_quality"]
    for language, candidate, baseline, tokens in (
        ("en", candidate_en, baseline_en, 4925),
        ("ja", candidate_ja, baseline_ja, 4942),
    ):
        if (
            candidate.get("status") != "IN_MEMORY_HARD_LATENT_NEW_DEV_PPL_ONLY_NO_EXPORT"
            or candidate.get("protocol") != "bos-ppl-v3-full-document-raw-targets"
            or baseline.get("status") != "COMPLETE"
            or baseline.get("kind") != "bf16_source"
            or baseline.get("protocol") != candidate["protocol"]
            or candidate.get("language") != language
            or baseline.get("language") != language
            or candidate.get("ids_sha256") != baseline.get("ids_sha256")
            or candidate.get("scored_tokens") != tokens
            or baseline.get("scored_tokens") != tokens
            or candidate.get("document_count") != 32
            or baseline.get("document_count") != 32
        ):
            raise ValueError(f"unmatched BOS new-dev PPL: {language}")
    if (
        candidate_en.get("candidates") != candidate_ja.get("candidates")
        or candidate_en.get("candidates") != candidate_quality.get("candidates")
        or candidate_en.get("excluded_modules") != candidate_ja.get("excluded_modules")
        or candidate_en.get("excluded_modules") != candidate_quality.get("excluded_modules")
        or candidate_en.get("selected_target_indices") != candidate_ja.get("selected_target_indices")
        or candidate_en.get("selected_target_indices") != candidate_quality.get("selected_target_indices")
        or candidate_en.get("token_manifest_sha256") != candidate_ja.get("token_manifest_sha256")
        or candidate_quality.get("status") != "IN_MEMORY_HARD_LATENT_NEW_DEV_QUALITY_ONLY_NO_EXPORT"
        or candidate_quality.get("split") != "validation"
        or candidate_quality.get("baseline_sha256") != sha256_file(args.baseline_quality)
        or baseline_quality.get("protocol", {}).get("split") != "validation"
        or candidate_quality["quality"].get("dataset_fingerprint")
        != baseline_quality.get("dataset_fingerprint")
        or candidate_quality["quality"].get("protocol_fingerprint")
        != baseline_quality.get("protocol_fingerprint")
    ):
        raise ValueError("candidate or instruction quality provenance mismatch")
    base = {
        "general_ppl": baseline_en["ppl"],
        "japanese_ppl": baseline_ja["ppl"],
        "instruction_score": baseline_quality["summary"]["instruction_score"],
        "collapse_count": baseline_quality["summary"]["collapse_count"],
    }
    candidate = {
        "general_ppl": candidate_en["ppl"],
        "japanese_ppl": candidate_ja["ppl"],
        "instruction_score": candidate_quality["quality"]["summary"]["instruction_score"],
        "collapse_count": candidate_quality["quality"]["summary"]["collapse_count"],
    }
    gate = quality_gate(base, candidate)
    report = {
        "status": "PASS_NEW_DEV_ONLY_NO_TERNARY_EXPORT" if gate["passed"] else "FAIL_NEW_DEV",
        "protocol": "bos-ppl-v3-full-document-raw-targets + v4-validation-instructions",
        "candidates": candidate_en["candidates"],
        "excluded_modules": candidate_en["excluded_modules"],
        "selected_target_indices": candidate_en.get("selected_target_indices"),
        "baseline": base,
        "candidate": candidate,
        "gate": gate,
        "input_sha256": {key: sha256_file(path) for key, path in paths.items()},
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "gate": gate}), flush=True)


if __name__ == "__main__":
    main()
