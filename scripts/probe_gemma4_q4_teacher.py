"""Check the dequantized Q4 HF teacher against a frozen llama.cpp result."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.q4_gguf_teacher import load_q4_text_weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    parser.add_argument("--gguf-package-dir", type=Path)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-docs", type=int, default=3)
    parser.add_argument("--max-ppl-difference", type=float, default=0.01)
    args = parser.parse_args()
    if args.gguf_package_dir:
        sys.path.insert(0, str(args.gguf_package_dir.resolve(strict=True)))
    if args.output.exists() or args.max_docs < 1 or args.max_ppl_difference <= 0:
        raise ValueError("invalid output, document limit or tolerance")
    lines = args.ids.read_text(encoding="ascii").splitlines()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if reference.get("protocol") != "bos-ppl-v3-full-document-raw-targets":
        raise ValueError("reference protocol mismatch")
    if args.max_docs > len(lines) or args.max_docs > len(reference["documents"]):
        raise ValueError("requested document count exceeds frozen reference")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(args.source.resolve()), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    model = load_model(cfg, args.source.resolve(), torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    bridge = load_q4_text_weights(model, args.gguf, expected_sha256=args.gguf_sha256)
    model.eval()
    documents: list[dict[str, float | int]] = []
    with torch.inference_mode():
        for index, line in enumerate(lines[: args.max_docs]):
            ids = torch.tensor([int(value) for value in line.split()], device="cuda:0")
            if ids.numel() < 3 or ids.numel() > 512 or int(ids[0]) != 2:
                raise ValueError(f"invalid BOS token sequence at document {index}")
            logits = model(input_ids=ids.unsqueeze(0)).logits.float()
            nll = float(functional.cross_entropy(logits[0, 1:-1], ids[2:], reduction="sum"))
            count = int(ids.numel() - 2)
            if count != reference["documents"][index]["scored_tokens"]:
                raise ValueError("reference token count mismatch")
            documents.append({"scored_tokens": count, "nll_sum": nll})
            print(json.dumps({"document": index + 1, "nll_sum": nll, "scored_tokens": count}), flush=True)
    total_tokens = sum(int(row["scored_tokens"]) for row in documents)
    total_nll = math.fsum(float(row["nll_sum"]) for row in documents)
    reference_nll = math.fsum(float(row["nll_sum"]) for row in reference["documents"][: args.max_docs])
    ppl = math.exp(total_nll / total_tokens)
    reference_ppl = math.exp(reference_nll / total_tokens)
    difference = abs(ppl / reference_ppl - 1)
    result = {
        "status": "PASS_PARITY" if difference <= args.max_ppl_difference else "FAIL_PARITY",
        "source": str(args.source.resolve()),
        "bridge": bridge,
        "token_ids_sha256": hashlib.sha256(args.ids.read_bytes()).hexdigest(),
        "llama_cpp_reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "document_count": len(documents),
        "scored_tokens": total_tokens,
        "hf_q4_ppl": ppl,
        "llama_cpp_q4_ppl": reference_ppl,
        "relative_ppl_difference": difference,
        "limit": args.max_ppl_difference,
        "documents": documents,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "documents"}), flush=True)
    if result["status"] != "PASS_PARITY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
