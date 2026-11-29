"""Apply the frozen Qwen3 gates to real native scores; incomplete evidence never passes."""

import argparse
import json
import sys
from pathlib import Path

from openternary.research.qwen_acceptance import (
    instruction_gate,
    paired_ppl_upper,
    structural_gate,
    verified_diagnostic,
    verified_instructions,
    verified_ppl,
)
from openternary.services.artifacts import file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["0.6B", "1.7B"], required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--reference-gguf", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--diagnostic-ids", type=Path)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("fresh report required")
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    import gguf

    from openternary.research.qwen_codec import TYPE_ID, unpack
    from openternary.research.qwen_gguf import PROJECTION

    reader = gguf.GGUFReader(args.gguf)
    total, ternary = 0, 0
    for tensor in reader.tensors:
        if PROJECTION.fullmatch(tensor.name):
            total += tensor.n_elements
            if tensor.tensor_type == TYPE_ID:
                unpack(tensor.data)
                ternary += tensor.n_elements
    diagnostic = None
    if args.diagnostic is not None:
        if args.diagnostic_ids is None:
            parser.error("--diagnostic requires --diagnostic-ids")
        scorer = json.loads((args.candidate / "ppl-en.json").read_text())["protocol_evidence"]["scorer_sha256"]
        diagnostic = verified_diagnostic(args.diagnostic, args.gguf, args.diagnostic_ids, scorer)
    report = {
        "scope": args.split,
        "model": args.model,
        "model_sha256": file_hash(args.gguf),
        "structure": structural_gate(
            model=args.model,
            file_bytes=args.gguf.stat().st_size,
            reference_bytes=args.reference_gguf.stat().st_size,
            ternary_projection_parameters=ternary,
            projection_parameters=total,
            diagnostic_ja_ppl=diagnostic,
        ),
        "ppl": {},
        "instructions": {},
        "missing": [],
    }
    for language in ("en", "ja"):
        before, after = args.reference / f"ppl-{language}.json", args.candidate / f"ppl-{language}.json"
        if not before.exists() or not after.exists():
            report["missing"].append(f"ppl-{language}")
            continue
        baseline = verified_ppl(before, model_sha256=file_hash(args.reference_gguf), split=args.split)
        candidate = verified_ppl(after, model_sha256=file_hash(args.gguf), split=args.split)
        for key in ("execution_sha256", "data_manifest_sha256", "split", "scorer_sha256", "generation_sha256"):
            if baseline["protocol_evidence"][key] != candidate["protocol_evidence"][key]:
                raise ValueError(f"evaluation protocol mismatch: {key}")
        report["ppl"][language] = paired_ppl_upper(
            baseline["documents"], candidate["documents"], minimum_articles=128 if args.split == "dev" else 256
        )
    before, after = args.reference / "instructions.json", args.candidate / "instructions.json"
    if before.exists() and after.exists():
        expected = (32 if args.split == "dev" else 64) * 3
        baseline = verified_instructions(
            before, json.loads((args.reference / "ppl-en.json").read_text())["protocol_evidence"], expected
        )
        candidate = verified_instructions(
            after, json.loads((args.candidate / "ppl-en.json").read_text())["protocol_evidence"], expected
        )
        for mode in ("nonthinking", "thinking"):
            expected = (32 if args.split == "dev" else 64) * 3
            if len(baseline[mode]["records"]) != expected or len(candidate[mode]["records"]) != expected:
                report["missing"].append(f"complete-{mode}-instructions")
            else:
                report["instructions"][mode] = instruction_gate(baseline[mode]["records"], candidate[mode]["records"])
    else:
        report["missing"].append("instructions")
    passed = (
        not report["missing"]
        and report["structure"]["pass"]
        and all(row["pass"] for category in ("ppl", "instructions") for row in report[category].values())
    )
    report["status"] = (
        ("PASS_DEV" if args.split == "dev" else "PASS_SINGLE_FINAL_CANDIDATE") if passed else "NOT_ACCEPTED"
    )
    report["repeated_seed_acceptance"] = "requires at least two independently trained successful seeds per model"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
