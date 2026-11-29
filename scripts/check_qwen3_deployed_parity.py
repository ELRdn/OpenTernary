"""Compare deployed Python FP32 with whole-document native CPU scores."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from openternary.research.qwen_deployed import restore_gguf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_source / "gguf-py"))
    if args.output.exists():
        raise ValueError("fresh output required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    model.requires_grad_(False)
    types = restore_gguf(model, args.gguf)
    model.to("cuda")
    if args.trace:
        args.trace.mkdir(parents=True, exist_ok=True)

        def capture(name):
            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    output = output[0]
                output.detach().float().cpu().numpy().tofile(args.trace / (name + ".f32"))

            return hook

        for name, native in {
            "model.embed_tokens": "embd",
            "model.layers.0.input_layernorm": "attn_norm-0",
            "model.layers.0.post_attention_layernorm": "ffn_norm-0",
            "model.layers.0.self_attn.q_norm": "Qcur_normed-0",
            "model.layers.0.self_attn.k_norm": "Kcur_normed-0",
            "model.layers.0.mlp.up_proj": "ffn_up-0",
            "model.layers.0.mlp.gate_proj": "ffn_gate-0",
            "model.layers.0.mlp.down_proj": "ffn_out-0",
            "model.layers.0": "l_out-0",
            "model.norm": "result_norm",
        }.items():
            model.get_submodule(name).register_forward_hook(capture(native))
    reference = json.loads(args.native.read_text())["documents"]
    rows = [[int(n) for n in line.split()] for line in args.ids.read_text().splitlines()]
    results = []
    for ids, native in zip(rows, reference, strict=True):
        tokens = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            logits = model(input_ids=tokens, use_cache=False).logits.float()
            nll = float(F.cross_entropy(logits[0, :-1], tokens[0, 1:], reduction="sum"))
        delta = abs(nll - native["nll_sum"]) / (len(ids) - 1)
        results.append(
            {
                "python_nll_sum": nll,
                "native_nll_sum": native["nll_sum"],
                "absolute_mean_nll_delta": delta,
                "pass": delta <= 0.001,
            }
        )
    report = {
        "status": "PASS" if all(r["pass"] for r in results) else "FAIL_RUNTIME_EQUIVALENCE",
        "dtype": "float32",
        "protected_types": types,
        "tolerance": 0.001,
        "documents": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "documents": results}), flush=True)
    if report["status"] != "PASS":
        raise RuntimeError("deployed numerical equivalence failed")


if __name__ == "__main__":
    main()
