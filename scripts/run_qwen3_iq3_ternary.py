"""Run an explicit stage of the frozen Qwen3 IQ3-baseline research campaign."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Windows ROCm must select rocBLAS/Tensile before torch initializes its context.
os.environ["TORCH_BLAS_PREFER_CUBLASLT"] = "0"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["capture", "fit", "teacher", "train"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--hessians", type=Path)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--reference", type=Path, help="native IQ3_M dev evaluation directory")
    parser.add_argument("--reference-model", type=Path, help="original IQ3_M GGUF backing the dev baseline")
    parser.add_argument("--readiness", type=Path, help="passing full-selected-projection QAT preflight report")
    parser.add_argument("--resume-audit", type=Path, help="passing fresh-process QAT continuation audit")
    parser.add_argument("--max-bytes", type=int)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    parser.add_argument("--rotated", action="store_true")
    parser.add_argument("--updates", type=int, help="smoke run only if below the frozen minimum hard updates")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3-iq3-ternary.yaml"))
    parser.add_argument("--execution", type=Path, default=Path("configs/qwen3-iq3-ternary-execution.yaml"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    from openternary.research.qwen_training import (
        capture_hessians,
        fit_allocate,
        qat_resume_inputs,
        teacher_cache,
        train,
    )

    config = yaml.safe_load(args.config.read_text())
    execution = yaml.safe_load(args.execution.read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required; no silent fallback")
    if args.stage == "capture":
        capture_hessians(args.source, args.data / "calibration.json", args.root)
    elif args.stage == "fit":
        if not all((args.base, args.hessians, args.max_bytes)):
            parser.error("fit requires --base, --hessians, --max-bytes")
        fit_allocate(
            args.source,
            args.base,
            args.hessians,
            args.root,
            rotated=args.rotated,
            seed=args.seed,
            max_bytes=args.max_bytes,
            **execution["fit"],
        )
    elif args.stage == "teacher":
        teacher_cache(
            args.source,
            args.data / "train.json",
            args.root,
            top_k=config["qat"]["teacher_top_k"],
            temperature=config["qat"]["temperature"],
            completion_cap=execution["training"]["teacher_completion_cap"],
            minimum_fraction=execution["training"]["minimum_fraction_per_format"],
        )
    else:
        if not all((args.base, args.allocation, args.teacher, args.reference, args.reference_model, args.readiness)):
            parser.error("train requires --base, --allocation, --teacher, --reference, --reference-model, --readiness")
        from openternary.research.qwen_acceptance import instruction_gate, verified_instructions, verified_ppl
        from openternary.services.artifacts import file_hash

        readiness = json.loads(args.readiness.read_text())
        if (
            args.updates is None
            or args.updates >= config["qat"]["soft_updates"] + config["qat"]["minimum_hard_updates"]
        ):
            if args.resume_audit is None:
                parser.error("long QAT requires --resume-audit")
            resume = json.loads(args.resume_audit.read_text())
            if (
                resume["status"] != "PASS"
                or not resume["checkpoint_state_exact"]
                or not resume["gguf_bytes_exact"]
                or resume["inputs"]
                != qat_resume_inputs(
                    args.source,
                    args.base,
                    args.allocation,
                    args.teacher,
                    args.data,
                    args.reference,
                    args.readiness,
                    args.reference_model,
                    config,
                    execution,
                )
            ):
                raise ValueError("fresh-process QAT resume audit failed or is stale")
        if (
            readiness["status"] != "PASS"
            or not readiness["resume_exact"]
            or readiness["allocation_sha256"] != file_hash(args.allocation / "allocation.json")
        ):
            raise ValueError("full selected-projection QAT runtime gate has not passed for this allocation")
        baseline_protocol = verified_ppl(
            args.reference / "ppl-en.json", model_sha256=file_hash(args.reference_model), split="dev"
        )["protocol_evidence"]
        evaluator_identity = subprocess.check_output(
            [
                str(REPO / ".venv/Scripts/python.exe"),
                "-c",
                "import sys; from pathlib import Path; from openternary.research.qwen_gguf import generation_identity; "
                "print(generation_identity(Path(sys.argv[1]), Path(sys.argv[2])))",
                str(args.source),
                str(args.llama_source.parent),
            ],
            cwd=REPO,
            text=True,
            timeout=30,
        ).strip()
        if (
            baseline_protocol["split"] != "dev"
            or baseline_protocol["data_manifest_sha256"] != file_hash(args.data / "data-manifest.json")
            or baseline_protocol["execution_sha256"] != file_hash(args.execution)
            or baseline_protocol["generation_sha256"] != evaluator_identity
        ):
            raise ValueError("QAT selection requires dev evidence")
        baseline = verified_instructions(
            args.reference / "instructions.json",
            baseline_protocol,
            config["data"]["instruction_dev_total"] * len(execution["generation"]["seeds"]),
        )
        for mode in ("nonthinking", "thinking"):
            records = baseline[mode]["records"]
            if (
                len(records) != config["data"]["instruction_dev_total"] * len(execution["generation"]["seeds"])
                or not instruction_gate(records, records)["valid"]
            ):
                raise ValueError("IQ3_M instruction baseline is incomplete or completion below 80%; no long QAT")
        train(
            args.source,
            args.base,
            args.allocation,
            args.teacher,
            args.root,
            config["qat"],
            seed=args.seed,
            checkpoint_every=execution["training"]["checkpoint_every"],
            dev_data=args.data,
            reference=args.reference,
            dev_every=execution["training"]["dev_every"],
            generation=execution["generation"],
            updates=args.updates,
        )


if __name__ == "__main__":
    main()
