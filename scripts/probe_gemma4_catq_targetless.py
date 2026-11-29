"""Independent model load with forbidden target reads; compare to established reload logits."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import install_bundle, untargeted_parameter_fingerprint
from openternary.research.catq_joint_runner import atomic_json, digest
from openternary.research.catq_targetless_loader import load_without_original_targets
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--mode", choices=("reference", "targetless"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    source, bundle, manifest = (Path(spec[k]) for k in ("source", "original_bundle", "canonical_manifest"))
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    if args.mode == "targetless":
        model, audit = load_without_original_targets(source=source, bundle=bundle, manifest=manifest)
    else:
        cfg = load_config(
            config_path="configs/gemma4-e2b.yaml",
            cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
        )
        model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
        model.get_submodule("model.language_model").config._attn_implementation = "eager"
        install_bundle(model, bundle, source=source, rotation_manifest=manifest)
        audit = {"status": "REFERENCE"}
    cache = Path(spec["teacher_cache"])
    entry = json.loads((cache / "manifest.json").read_text())["entries"]["train"][0]
    if sha256_file(cache / entry["file"]) != entry["sha256"]:
        raise ValueError("probe input changed")
    tensors = load_file(str(cache / entry["file"]), device="cpu")
    ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits.cpu()
    audit.update(
        logits_sha256=digest(logits),
        untargeted=untargeted_parameter_fingerprint(model, canonical_target_names(manifest, source)),
        input_sha256=entry["sha256"],
    )
    if args.reference:
        prior = json.loads(args.reference.read_text())
        expected = load_file(str(args.reference.with_suffix(".safetensors")))["logits"]
        audit.update(
            logits_exact_equal=torch.equal(logits, expected),
            untargeted_equal=audit["untargeted"] == prior["untargeted"],
        )
        if not audit["logits_exact_equal"] or not audit["untargeted_equal"]:
            atomic_json(args.output, audit)
            raise ValueError("targetless model differs from established reload")
        audit["status"] = "PASS_TARGETLESS_RECONSTRUCTION"
    else:
        save_file({"logits": logits.contiguous()}, str(args.output.with_suffix(".safetensors")))
    atomic_json(args.output, audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "source_tensor_reads"}), flush=True)


if __name__ == "__main__":
    main()
