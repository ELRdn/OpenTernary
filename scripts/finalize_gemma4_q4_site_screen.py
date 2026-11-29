"""Summarize the saved Q4_K_M one-tensor ternary sensitivity screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openternary.benchmark.acceptance import compare_quality_metrics

LABELS = (
    "token-embd", "attn-k0", "attn-v0", "proj34", "inp-gate0",
    "attn-o0", "inp-gate34", "attn-o1", "attn-k4", "attn-v4",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def instruction_metrics(path: Path, expected_dataset_hash: str) -> tuple[float, int, int]:
    obj = read(path)
    if obj["status"] != "COMPLETE" or obj["protocol"]["dataset_sha256"] != expected_dataset_hash:
        raise ValueError(f"instruction protocol mismatch: {path}")
    if len(obj["rows"]) != 64 or len(obj["score"]["results"]) != 64:
        raise ValueError(f"instruction count mismatch: {path}")
    exact = sum(bool(row["exact_match"]) for row in obj["score"]["results"])
    return 100 * exact / 64, exact, obj["score"]["flagged_outputs"]


def main(run: Path, baseline: Path, q4_run: Path, result: Path) -> None:
    if result.exists():
        raise FileExistsError(result)
    dataset_hash = "236595cebf6e069bd821e18eb71ea48446ba45d0656b5435288fd4d2c843a26d"
    bf16_instruction = instruction_metrics(q4_run / "instructions_bf16_full.json", dataset_hash)
    q4_instruction = instruction_metrics(q4_run / "instructions_Q4_K_M_full.json", dataset_hash)

    def control(prefix: str, instruction: tuple[float, int, int]) -> dict:
        en = read(baseline / f"gguf_{prefix}_en.json")
        ja = read(baseline / f"gguf_{prefix}_ja.json")
        if en["scored_tokens"] != 4925 or ja["scored_tokens"] != 4942:
            raise ValueError("baseline target counts differ")
        return {
            "general_ppl": en["ppl"], "japanese_ppl": ja["ppl"],
            "instruction_score": instruction[0], "instruction_exact": instruction[1],
            "collapse_count": instruction[2],
        }

    controls = {"gguf_bf16": control("bf16", bf16_instruction), "gguf_q4km": control("q4km", q4_instruction)}
    rows = []
    for label in LABELS:
        manifest = read(run / f"{label}.manifest.json")
        row = {"label": label, "tensor": manifest["selected_tensor"], "manifest": f"{label}.manifest.json"}
        en_path = run / f"{label}-en.json"
        if not en_path.exists() and (run / f"{label}-en-3.json").exists():
            en_path = run / f"{label}-en-3.json"
            row["early_screen_only"] = True
        for language, path, count in (("en", en_path, 4925), ("ja", run / f"{label}-ja.json", 4942)):
            if path.exists():
                obj = read(path)
                if obj["protocol"] != "bos-ppl-v3-full-document-raw-targets":
                    raise ValueError(f"unexpected PPL protocol: {path}")
                if not row.get("early_screen_only") and obj["scored_tokens"] != count:
                    raise ValueError(f"target mismatch: {path}")
                row[f"{language}_ppl"] = obj["ppl"]
                row[f"{language}_scored_tokens"] = obj["scored_tokens"]
        instruction_path = run / f"{label}-instructions.json"
        if instruction_path.exists():
            score, exact, collapse = instruction_metrics(instruction_path, dataset_hash)
            row.update({"instruction_score": score, "instruction_exact": exact, "collapse_count": collapse})
        if all(key in row for key in ("en_ppl", "ja_ppl", "instruction_score")):
            candidate = {
                "general_ppl": row["en_ppl"], "japanese_ppl": row["ja_ppl"],
                "instruction_score": row["instruction_score"], "collapse_count": row["collapse_count"],
            }
            row["vs_q4"] = compare_quality_metrics(controls["gguf_q4km"], candidate)
            row["vs_gguf_bf16"] = compare_quality_metrics(controls["gguf_bf16"], candidate)
        else:
            row["status"] = "EARLY_SCREEN_ONLY_OR_PPL_FAIL"
        rows.append(row)

    selected = next(row for row in rows if row["label"] == "attn-v4")
    if not selected["vs_q4"]["accepted"] or not selected["vs_gguf_bf16"]["accepted"]:
        raise AssertionError("selected candidate did not pass fixed gate")
    byte_audit = read(run / "attn-v4-byte-audit.json")
    if byte_audit["unchanged_tensors_byte_identical"] != 540 or not byte_audit["selected_hard_ternary_f16_exact"]:
        raise AssertionError("selected candidate byte audit failed")
    repeat = {}
    for language in ("en", "ja"):
        first = read(run / f"attn-v4-{language}.json")
        second = read(run / f"attn-v4-{language}-repeat.json")
        repeat[f"{language}_ppl_json_equal"] = first == second
    first_instruction = read(run / "attn-v4-instructions.json")
    second_instruction = read(run / "attn-v4-instructions-repeat.json")
    repeat["instruction_scores_equal"] = first_instruction["score"] == second_instruction["score"]
    repeat["instruction_response_texts_equal"] = [r["response_text"] for r in first_instruction["rows"]] == [
        r["response_text"] for r in second_instruction["rows"]
    ]
    if not all(repeat.values()):
        raise AssertionError(f"fresh-process repeat differed: {repeat}")

    result.write_text(json.dumps({
        "status": "ONE_SITE_BOS_NEW_DEV_PASS",
        "scope": "single tensor G128 hard ternary from dequantized GGUF Q4_K_M, F16 fake representation, llama.cpp CPU text",
        "final_test": "SEALED_NOT_ACCESSED",
        "baseline_controls": controls,
        "candidates": rows,
        "selected": selected["label"],
        "selected_byte_audit": byte_audit,
        "fresh_process_repeat": repeat,
        "acceptance_limits": "English and Japanese PPL <= +2%; instruction >= -2 points; composite > 0; collapse 0",
        "limitations": ["single dev split", "one tensor only", "not native packed ternary", "no QAT", "no multimodal test"],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--q4-run", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    main(args.run, args.baseline, args.q4_run, args.result)
