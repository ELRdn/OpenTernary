"""Publish a hard 205-target bundle from a completed training checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.quant.rotation import load_rotation_plan
from openternary.research.global_ternary.artifacts import export_bundle
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.lrqat_linear import install_global_ternary
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rotation-manifest", type=Path, required=True)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    manifest = args.rotation_manifest.resolve()
    run = args.training_run.resolve()
    bundle = args.bundle.resolve()
    if bundle.exists():
        raise FileExistsError(bundle)
    names = canonical_target_names(manifest, source)
    identity = json.loads((run / "identity.json").read_text(encoding="utf-8"))
    if (
        identity["source_identity"] != snapshot_identity(source)
        or identity["rotation_manifest_sha256"] != sha256_file(manifest)
        or identity["target_count"] != len(names)
    ):
        raise ValueError("training identity mismatch")
    checkpoint = run / "checkpoint_latest.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["state"]
    if payload["schema_version"] != 1 or set(payload["parameters"]) != set(names) or state["update"] < 1:
        raise ValueError("incomplete training checkpoint")
    if identity["rank"] and (
        state.get("hard_updates", 0) < 1
        or not (run / "training_metrics.jsonl").is_file()
        or json.loads((run / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])[
            "lambda_mix"
        ]
        != 1.0
    ):
        raise ValueError("ranked candidate has not completed a hard training update")
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": identity["seed"]},
    )
    rotations, _ = load_rotation_plan(manifest, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    modules = install_global_ternary(model, rotations, rank=identity["rank"], seed=identity["seed"])
    with torch.no_grad():
        for name in names:
            saved = payload["parameters"][name]
            module = modules[name]
            module.log_scale.copy_(saved["log_scale"].to(module.log_scale.device))
            if identity["rank"]:
                assert module.adapter_a is not None and module.adapter_b is not None
                module.adapter_a.copy_(saved["adapter_a"].to(module.adapter_a.device))
                module.adapter_b.copy_(saved["adapter_b"].to(module.adapter_b.device))
            module.lambda_mix = 1.0
    manifest_path = export_bundle(bundle, modules, source=source, rotation_manifest=manifest)
    report = {
        "status": "BUNDLE_EXPORTED_NOT_QUALITY_ACCEPTED",
        "training_run": str(run),
        "checkpoint_sha256": sha256_file(checkpoint),
        "training_update": state["update"],
        "processed_tokens": state["processed_tokens"],
        "processed_nonpad_tokens": state.get("processed_nonpad_tokens"),
        "bundle_manifest": str(manifest_path),
        "bundle_manifest_sha256": sha256_file(manifest_path),
    }
    (bundle / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
