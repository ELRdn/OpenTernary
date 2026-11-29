"""Compare a hard-latent HF candidate with the verified HF-restored GGUF Q4 teacher."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from openternary.research.global_ternary.contracts import quality_gate, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-en", type=Path, required=True)
    parser.add_argument("--candidate-ja", type=Path, required=True)
    parser.add_argument("--candidate-quality", type=Path, required=True)
    parser.add_argument("--q4-parity-en", type=Path, required=True)
    parser.add_argument("--q4-parity-ja", type=Path, required=True)
    parser.add_argument("--q4-quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    paths = {
        "candidate_en": args.candidate_en,
        "candidate_ja": args.candidate_ja,
        "candidate_quality": args.candidate_quality,
        "q4_en": args.q4_parity_en,
        "q4_ja": args.q4_parity_ja,
        "q4_quality": args.q4_quality,
    }
    data = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    en, ja, quality = data["candidate_en"], data["candidate_ja"], data["candidate_quality"]
    q4_en, q4_ja, q4_quality = data["q4_en"], data["q4_ja"], data["q4_quality"]
    for language, candidate, teacher, tokens in (("en", en, q4_en, 4925), ("ja", ja, q4_ja, 4942)):
        candidate_docs = candidate.get("documents", [])
        teacher_docs = teacher.get("documents", [])
        if (
            candidate.get("status") != "IN_MEMORY_HARD_LATENT_NEW_DEV_PPL_ONLY_NO_EXPORT"
            or candidate.get("protocol") != "bos-ppl-v3-full-document-raw-targets"
            or candidate.get("language") != language
            or candidate.get("document_count") != 32
            or candidate.get("scored_tokens") != tokens
            or teacher.get("status") != "PASS_PARITY"
            or teacher.get("document_count") != 32
            or teacher.get("scored_tokens") != tokens
            or candidate.get("ids_sha256") != teacher.get("token_ids_sha256")
            or len(candidate_docs) != 32
            or len(teacher_docs) != 32
            or [row["scored_tokens"] for row in candidate_docs]
            != [row["scored_tokens"] for row in teacher_docs]
            or sum(row["scored_tokens"] for row in candidate_docs) != tokens
            or any(row["scored_tokens"] < 1 for row in candidate_docs)
            or not math.isclose(
                math.exp(math.fsum(row["nll_sum"] for row in candidate_docs) / tokens), candidate["ppl"], rel_tol=1e-6
            )
            or not math.isclose(
                math.exp(math.fsum(row["nll_sum"] for row in teacher_docs) / tokens), teacher["hf_q4_ppl"], rel_tol=1e-6
            )
        ):
            raise ValueError(f"candidate/Q4 BOS token mismatch: {language}")
    gguf_sha = q4_quality.get("bridge", {}).get("gguf_sha256")
    if (
        not isinstance(gguf_sha, str)
        or any(
            candidate.get("base_text_weights") != "gguf_q4_restored"
            or candidate.get("base_bridge", {}).get("gguf_sha256") != gguf_sha
            for candidate in (en, ja, quality)
        )
        or q4_en["bridge"].get("gguf_sha256") != gguf_sha
        or q4_ja["bridge"].get("gguf_sha256") != gguf_sha
        or q4_quality.get("status") != "Q4_GGUF_TEACHER_HF_NEW_DEV_QUALITY_ONLY"
        or q4_quality.get("split") != "validation"
        or quality.get("status") != "IN_MEMORY_HARD_LATENT_NEW_DEV_QUALITY_ONLY_NO_EXPORT"
        or quality.get("split") != "validation"
        or en.get("candidates") != ja.get("candidates")
        or en.get("candidates") != quality.get("candidates")
        or en.get("selected_target_indices") != ja.get("selected_target_indices")
        or en.get("selected_target_indices") != quality.get("selected_target_indices")
        or en.get("excluded_modules") != ja.get("excluded_modules")
        or en.get("excluded_modules") != quality.get("excluded_modules")
        or quality.get("data_sha256") != q4_quality.get("data_sha256")
        or quality["quality"].get("dataset_fingerprint") != q4_quality["quality"].get("dataset_fingerprint")
        or quality["quality"].get("protocol_fingerprint") != q4_quality["quality"].get("protocol_fingerprint")
        or q4_quality.get("final_test") != "SEALED_NOT_ACCESSED"
    ):
        raise ValueError("candidate/Q4 teacher quality provenance mismatch")
    baseline = {
        "general_ppl": q4_en["hf_q4_ppl"],
        "japanese_ppl": q4_ja["hf_q4_ppl"],
        "instruction_score": q4_quality["quality"]["summary"]["instruction_score"],
        "collapse_count": q4_quality["quality"]["summary"]["collapse_count"],
    }
    candidate = {
        "general_ppl": en["ppl"],
        "japanese_ppl": ja["ppl"],
        "instruction_score": quality["quality"]["summary"]["instruction_score"],
        "collapse_count": quality["quality"]["summary"]["collapse_count"],
    }
    gate = quality_gate(baseline, candidate)
    report = {
        "status": "PASS_Q4_RELATIVE_NEW_DEV_ONLY_NO_TERNARY_EXPORT" if gate["passed"] else "FAIL_Q4_RELATIVE_NEW_DEV",
        "protocol": "same-HF Q4-restored teacher + BOS full-document PPL + v4 validation instructions",
        "q4_gguf_sha256": gguf_sha,
        "candidate_base_text_weights": "gguf_q4_restored",
        "candidates": en["candidates"],
        "selected_target_indices": en.get("selected_target_indices"),
        "baseline_q4": baseline,
        "candidate": candidate,
        "gate": gate,
        "input_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "final_test": "SEALED_NOT_ACCESSED",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "gate": gate}), flush=True)


if __name__ == "__main__":
    main()
