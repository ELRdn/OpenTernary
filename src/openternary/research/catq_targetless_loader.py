"""Construct hard inference with original target tensor reads explicitly forbidden."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForMultimodalLM, GenerationConfig

from openternary.research.catq_artifacts import ExportedCatQLinear, verify_bundle


def load_without_original_targets(*, source: Path, bundle: Path, manifest: Path) -> tuple[Any, dict[str, Any]]:
    verified = verify_bundle(bundle, source=source, rotation_manifest=manifest)
    target_weights = {name + ".weight" for name in verified["entries"]}
    config = AutoConfig.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    config.text_config._attn_implementation = "eager"
    with init_empty_weights():
        model = AutoModelForMultimodalLM.from_config(config, dtype=torch.bfloat16, trust_remote_code=False)
    reads = []
    # safetensors maps the container; tensor values for the canonical 205 weights are never requested.
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())

        def guarded_read(name: str) -> torch.Tensor:
            if name in target_weights:
                raise RuntimeError(f"original target read forbidden: {name}")
            reads.append(name)
            return cast(torch.Tensor, handle.get_tensor(name))

        for name, expected in list(model.named_parameters()) + list(model.named_buffers()):
            if name in target_weights or name == "lm_head.weight":
                continue
            if name not in keys:
                if expected.device.type == "meta":
                    raise ValueError(f"missing source parameter: {name}")
                continue
            value = guarded_read(name)
            if value.shape != expected.shape:
                raise ValueError(f"source shape mismatch: {name}")
            parent_name, child = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            value = value.to(dtype=expected.dtype, device="cuda:0")
            if isinstance(expected, torch.nn.Parameter):
                value = torch.nn.Parameter(value, requires_grad=False)
            setattr(parent, child, value)
    for name, entry in verified["entries"].items():
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        original = getattr(parent, child)
        if not isinstance(original, torch.nn.Linear) or original.weight.device.type != "meta":
            raise ValueError("expected an unread meta target Linear")
        original.to_empty(device="cuda:0")
        saved = load_file(str(bundle / entry["file"]), device="cpu")
        setattr(parent, child, ExportedCatQLinear(original, saved["codes"], saved["scales"]))
    model.tie_weights()
    if any(p.device.type == "meta" for p in model.parameters()):
        raise ValueError("unresolved meta parameter after guarded load")
    model.to("cuda:0").eval()
    model.generation_config = GenerationConfig.from_pretrained(str(source), local_files_only=True)
    return model, {
        "status": "TARGET_VALUES_NOT_READ",
        "target_tensor_read_count": 0,
        "forbidden_target_count": len(target_weights),
        "source_tensor_reads": reads,
        "training_state_reads": 0,
        "scope": "source container metadata is inspected; original 205 target tensor values are not requested",
    }
