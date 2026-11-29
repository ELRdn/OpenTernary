"""Compare local QAT-to-ternary fits against one frozen Q4 teacher cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from openternary.research.global_ternary.contracts import sha256_file
from openternary.research.q4_ternary_fit import FitConfig, fit_projection, rotate_pair
from openternary.research.ternary_convergence import nearest_g128_ternary
from openternary.services.identity import snapshot_identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--proximity-weight", type=float, default=0.1)
    parser.add_argument("--rotations", nargs="+", default=["identity", "signed_hadamard_128", "signed_hadamard_1024"])
    args = parser.parse_args()
    source, cache_dir = args.source.resolve(strict=True), args.cache_dir.resolve(strict=True)
    if args.output_dir.exists() or args.steps < 3 or args.rounds < 1 or args.proximity_weight < 0:
        raise ValueError("existing output directory or invalid fit budget")
    allowed_rotations = {"identity", "signed_hadamard_128", "signed_hadamard_1024"}
    if len(set(args.rotations)) != len(args.rotations) or not set(args.rotations) <= allowed_rotations:
        raise ValueError("invalid or duplicate rotation method")
    cache_path = cache_dir / "manifest.json"
    manifest = json.loads(cache_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("split") != "train"
        or manifest.get("source_identity") != snapshot_identity(source)
        or len(manifest.get("rows", [])) < 2
    ):
        raise ValueError("Q4 train cache provenance/completion mismatch")
    name = manifest["module"]
    key = name + ".weight"
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as handle:
        qat_weight = handle.get_tensor(key).float().contiguous()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    qat_weight = qat_weight.to(device)
    rows = []
    for entry in manifest["rows"]:
        path = cache_dir / entry["file"]
        if path.resolve().parent != cache_dir or sha256_file(path) != entry["sha256"]:
            raise ValueError("teacher cache shard mismatch")
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            if not {"input", "output"}.issubset(shard.keys()):
                raise ValueError("unexpected cache tensors")
            rows.append({key: shard.get_tensor(key).to(device) for key in ("input", "output")})
    train_input = torch.cat([item["input"] for item in rows[:-1]])
    train_output = torch.cat([item["output"] for item in rows[:-1]])
    held_input, held_output = rows[-1]["input"], rows[-1]["output"]
    root = args.output_dir
    root.mkdir(parents=False)
    arms = []
    for method in args.rotations:
        latent = None
        history = []
        for round_index in range(args.rounds):
            latent, report = fit_projection(
                qat_weight,
                train_input,
                train_output,
                name=name,
                config=FitConfig(steps=args.steps, rotation=method, proximity_weight=args.proximity_weight),
                initial_latent=latent,
            )
            report["round"] = round_index + 1
            history.append(report)
            checkpoint = root / f"latent-{method}-round-{round_index + 1:02d}.safetensors"
            save_file({"latent_fp32": latent.cpu().contiguous()}, str(checkpoint))
            if report["convergence"]["converged"]:
                break
        report["round_history"] = history[:-1]
        with torch.no_grad():
            rotated_input, _ = rotate_pair(held_input, qat_weight, method=method, name=name, seed=42)
            hard, _, _ = nearest_g128_ternary(latent)
            prediction = torch.nn.functional.linear(rotated_input, hard)
            held_loss = float((prediction - held_output).square().mean() / held_output.square().mean().clamp_min(1e-8))
        filename = f"latent-{method}.safetensors"
        save_file({"latent_fp32": latent.cpu().contiguous()}, str(root / filename))
        report["held_train_row_hard_loss"] = held_loss
        report["latent_file"] = filename
        report["latent_sha256"] = sha256_file(root / filename)
        arms.append(report)
        print(
            json.dumps({"rotation": method, "held_loss": held_loss, "convergence": report["convergence"]}), flush=True
        )
    result = {
        "status": "LOCAL_FIT_ONLY_NO_TERNARY_EXPORT",
        "source_identity": snapshot_identity(source),
        "cache_manifest_sha256": sha256_file(cache_path),
        "module": name,
        "train_rows": len(rows) - 1,
        "held_train_rows": 1,
        "proximity_weight": args.proximity_weight,
        "arms": arms,
    }
    (root / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
