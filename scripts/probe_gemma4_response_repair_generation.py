"""Compare native BF16 and disabled-quantizer generation on train-only prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_checked import install_checked_targets
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split["final_test_access_count"] != 0 or not 1 <= args.count <= 32:
        raise ValueError("invalid train-only diagnostic")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    cfg = load_config(config_path="configs/gemma4-e2b.yaml", cli_overrides={
        "model.id": str(args.source), "device": "cuda", "dtype": "bf16", "seed": 42,
    })
    model = load_model(cfg, args.source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    ids_list = [torch.tensor(row["prompt_input_ids"], dtype=torch.long, device="cuda:0").unsqueeze(0)
                for row in split["train"][: args.count]]

    def generate(ids: torch.Tensor) -> list[int]:
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 do_sample=False, num_beams=1, max_new_tokens=64)[0]
        return out[ids.shape[-1] :].tolist()

    native = [generate(ids) for ids in ids_list]
    names = canonical_target_names(args.manifest, args.source)
    modules = install_checked_targets(model, names, rank=8, seed=42, stable_lowrank_outer=True)
    for module in modules.values():
        module.quant_enabled = False
    model.eval()
    wrapped = [generate(ids) for ids in ids_list]
    cases = []
    for index, (ids, bf16, noquant) in enumerate(zip(ids_list, native, wrapped, strict=True)):
        saved = json.loads((args.responses / f"reply-{index:04d}.json").read_text(encoding="utf-8"))
        if bf16 != saved["teacher_generated_token_ids"]:
            raise ValueError(f"fresh BF16 generation differs from saved teacher: {index}")
        # The same two paths are compared at a prompt prefix before free generation.
        with torch.inference_mode():
            full = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1].float()
            prefill = model(input_ids=ids[:, :-1], attention_mask=torch.ones_like(ids[:, :-1]), use_cache=True)
            decoded = model(input_ids=ids[:, -1:], attention_mask=torch.ones_like(ids),
                            past_key_values=prefill.past_key_values, use_cache=True).logits[:, -1].float()
        cases.append({"index": index, "native_equals_wrapped_tokens": bf16 == noquant,
                      "generated_length": len(bf16),
                      "wrapped_full_vs_cache_max_abs": float((full - decoded).abs().max()),
                      "wrapped_full_vs_cache_top1_same": int(full.argmax()) == int(decoded.argmax())})
    result = {
        "status": "PASS" if all(x["native_equals_wrapped_tokens"] and x["wrapped_full_vs_cache_top1_same"] for x in cases) else "DIAGNOSTIC_DIFFERENCE",
        "source_split_sha256": sha256_file(args.split),
        "response_identity_sha256": sha256_file(args.responses / "identity.json"),
        "target_count": len(modules), "quantizers_enabled": False,
        "train_only_cases": args.count, "cases": cases,
        "limitation": "Cache/full numeric comparison is on the wrapped no-quant path; float deltas are diagnostic, not a preregistered equality tolerance.",
        "final_test_access_count": 0,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "cases": len(cases),
                      "token_matches": sum(x["native_equals_wrapped_tokens"] for x in cases),
                      "cache_top1_matches": sum(x["wrapped_full_vs_cache_top1_same"] for x in cases)}))


if __name__ == "__main__":
    main()
