"""Exact 10-vs-5+5 fresh-process replay gate for the no-rotation outer-product recipe."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from probe_gemma4_catq_runtime import digest
from safetensors.torch import load_file

from openternary.adapters.runtime import load_model
from openternary.config.loader import load_config
from openternary.research.catq_no_rotation import RECIPE_VERSION, install_catq_targets
from openternary.research.global_ternary.contracts import canonical_target_names, sha256_file
from openternary.research.global_ternary.math import coarse_kl
from openternary.services.identity import snapshot_identity


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--stop-after", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.stop_after <= args.updates <= 10:
        raise ValueError("bounded replay requires 1..10 updates")
    source, manifest, cache, root = (
        args.source.resolve(),
        args.manifest.resolve(),
        args.teacher_cache.resolve(),
        args.run_dir.resolve(),
    )
    names = canonical_target_names(manifest, source)
    cache_manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if cache_manifest.get("source_identity") != snapshot_identity(source) or cache_manifest.get("status") != "COMPLETE":
        raise ValueError("teacher cache identity mismatch")
    entries = cache_manifest["entries"]["train"][: args.updates]
    if len(entries) != args.updates:
        raise ValueError("insufficient teacher rows")
    identity = {
        "recipe": RECIPE_VERSION + "+outer-lowrank",
        "stage": "hard",
        "rank": 8,
        "source_identity": snapshot_identity(source),
        "manifest_sha256": sha256_file(manifest),
        "teacher_cache_manifest_sha256": sha256_file(cache / "manifest.json"),
        "updates": args.updates,
        "target_count": len(names),
        "seed": 42,
    }
    if args.resume:
        if json.loads((root / "identity.json").read_text(encoding="utf-8")) != identity:
            raise ValueError("replay identity mismatch")
    else:
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=False)
        write_json(root / "identity.json", identity)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True, warn_only=False)
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={"model.id": str(source), "device": "cuda", "dtype": "bf16", "seed": 42},
    )
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"})
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    modules = install_catq_targets(model, names, rank=8, seed=42, stable_lowrank_outer=True)
    for module in modules.values():
        module.hard = True
        module.sharpness = 2.0
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW((p for _, p in params), lr=1e-4, weight_decay=0)
    checkpoint = root / "checkpoint_latest.pt"
    cursor = 0
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or not 0 < saved["cursor"] < args.stop_after:
            raise ValueError("checkpoint identity or cursor mismatch")
        prior_metrics = (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if len(prior_metrics) != saved["cursor"] or json.loads(prior_metrics[-1])["update"] != saved["cursor"]:
            raise ValueError("checkpoint and metrics cursor mismatch")
        with torch.no_grad():
            for name, param in params:
                param.copy_(saved["parameters"][name].to(param.device))
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        cursor = saved["cursor"]
    started = time.monotonic()
    for index in range(cursor, args.stop_after):
        entry = entries[index]
        shard = cache / entry["file"]
        if sha256_file(shard) != entry["sha256"]:
            raise ValueError("teacher cache shard hash mismatch")
        tensors = load_file(str(shard), device="cpu")
        ids = tensors["input_ids"].long().unsqueeze(0).to("cuda:0")
        attention = tensors["attention_mask"].long().unsqueeze(0).to("cuda:0")
        mask = tensors["loss_mask"].float().unsqueeze(0).to("cuda:0")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        begun = time.monotonic()
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits.float()
        kl = coarse_kl(
            logits,
            tensors["teacher_top_ids"].long().unsqueeze(0).to("cuda:0"),
            tensors["teacher_top_probs"].unsqueeze(0).to("cuda:0"),
            tensors["teacher_tail_prob"].unsqueeze(0).to("cuda:0"),
            temperature=2,
            mask=mask,
        )
        ce_items = functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
        )
        ce = (ce_items * mask[:, :-1].reshape(-1)).sum() / mask.sum()
        loss = kl + 0.1 * ce
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        logits_hash = digest(logits)
        loss.backward()
        grads = {name: digest(p.grad) for name, p in params if p.grad is not None}
        if len(grads) != len(params):
            raise ValueError("missing gradient")
        optimizer.step()
        metric = {
            "update": index + 1,
            "row_id": entry["row_id"],
            "logits_sha256": logits_hash,
            "kl": float(kl.item()),
            "ce": float(ce.item()),
            "gradient_sha256": grads,
            "post_step_sha256": {name: digest(p) for name, p in params},
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "update_seconds": time.monotonic() - begun,
            "nonpad_tokens": int(attention.sum().item()),
            "hard_only": True,
        }
        with (root / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metric, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {key: value for key, value in metric.items() if key not in {"gradient_sha256", "post_step_sha256"}}
            ),
            flush=True,
        )
    state = {
        "identity": identity,
        "cursor": args.stop_after,
        "parameters": {name: p.detach().cpu().clone() for name, p in params},
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "python_rng": random.getstate(),
    }
    temp = checkpoint.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(checkpoint)
    write_json(
        root / "terminal_status.json",
        {
            "status": "REPLAY_COMPLETE" if args.stop_after == args.updates else "PAUSED_FOR_REPLAY",
            "updates": args.stop_after,
            "elapsed_seconds": time.monotonic() - started,
            "checkpoint_sha256": sha256_file(checkpoint),
        },
    )


if __name__ == "__main__":
    main()
