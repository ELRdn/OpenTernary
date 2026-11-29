"""Independent HF reference for the pilot's whole-document GGUF scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.root / "source",
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to("cpu")
        .eval()
    )
    documents = []
    for language in ("en", "ja"):
        ids = [
            [int(n) for n in line.split()] for line in (args.root / f"pilot-{language}.ids").read_text().splitlines()
        ]
        gguf = json.loads((args.root / f"ppl-BF16-{language}.json").read_text())
        for row, reference in zip(ids, gguf["documents"], strict=True):
            with torch.inference_mode():
                tokens = torch.tensor([row], device=model.device)
                logits = model(input_ids=tokens).logits.float()
                loss = F.cross_entropy(logits[0, :-1], tokens[0, 1:], reduction="sum").item()
            count = len(row) - 1
            delta = abs(loss - reference["nll_sum"]) / count
            if reference["scored_tokens"] != count or not delta < 0.02:
                raise ValueError(f"HF/GGUF NLL mismatch: {language}, delta/token={delta}")
            documents.append(
                {
                    "language": language,
                    "scored_tokens": count,
                    "hf_nll_sum": loss,
                    "gguf_nll_sum": reference["nll_sum"],
                    "absolute_mean_nll_delta": delta,
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "status": "PASS",
                "torch": torch.__version__,
                "device": str(model.device),
                "mean_nll_tolerance": 0.02,
                "documents": documents,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
