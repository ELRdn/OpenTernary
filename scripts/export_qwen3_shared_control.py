"""Remove the redundant tied head, using its actual encoded values for embedding/head."""

import argparse
import json
import sys
from pathlib import Path

from openternary.research.qwen_ternary import copy_gguf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    import gguf

    reader = gguf.GGUFReader(args.base)
    tensors = {t.name: t for t in reader.tensors}
    output = tensors["output.weight"]
    if output.tensor_type not in {gguf.GGMLQuantizationType.Q6_K, gguf.GGMLQuantizationType.Q4_K}:
        raise ValueError("shared control requires a Q6_K or Q4_K head")
    if output.shape.tolist() != tensors["token_embd.weight"].shape.tolist():
        raise ValueError("tied head shape mismatch")
    report = copy_gguf(
        args.base,
        args.output,
        {"token_embd.weight": (output.data, output.tensor_type)},
        omit={"output.weight"},
        metadata={"openternary.shared_head": output.tensor_type.name},
    )
    args.output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"bytes": report["file_bytes"], "MiB": report["file_bytes"] / 2**20}))


if __name__ == "__main__":
    main()
