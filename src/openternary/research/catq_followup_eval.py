"""Fresh hard-only evaluation on explicitly allowlisted, already open datasets."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from openternary.adapters.runtime import load_model, load_processor
from openternary.benchmark import runner
from openternary.benchmark.quality_runner import run_quality_benchmark
from openternary.config.loader import load_config
from openternary.research.catq_artifacts import install_bundle, untargeted_parameter_fingerprint
from openternary.research.catq_joint_runner import atomic_json
from openternary.research.global_ternary.contracts import canonical_target_names, quality_gate, sha256_file
from openternary.services.identity import snapshot_identity


def evaluate(
    *, spec: dict[str, Any], dataset: str, output: Path, bundle: Path | None = None, baseline: Path | None = None
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    # No arbitrary test path is accepted by this follow-up evaluator.
    if dataset not in {"dev", "v4", "v5"}:
        raise ValueError("only previously opened dev/v4/v5 are allowed")
    registered = spec["evaluation"][dataset]
    data, split = Path(registered["path"]), registered["split"]
    if sha256_file(data) != registered["sha256"]:
        raise ValueError("evaluation data changed since registration")
    source, manifest = Path(spec["source"]), Path(spec["canonical_manifest"])
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.set_per_process_memory_fraction(0.8, 0)
    started = time.monotonic()
    cfg = load_config(
        config_path="configs/gemma4-e2b.yaml",
        cli_overrides={
            "model.id": str(source),
            "device": "cuda",
            "dtype": "bf16",
            "seed": 42,
        },
    )
    processor = load_processor(cfg, source)
    model = load_model(cfg, source, torch.bfloat16, {"": "cuda:0"}).eval()
    model.get_submodule("model.language_model").config._attn_implementation = "eager"
    names = canonical_target_names(manifest, source)
    original_hash = untargeted_parameter_fingerprint(model, names)
    if bundle is not None:
        if baseline is None:
            raise ValueError("matched BF16 report required")
        installed = install_bundle(model, bundle, source=source, rotation_manifest=manifest)
        if len(installed) != 205 or original_hash != untargeted_parameter_fingerprint(model, names):
            raise ValueError("target set or untargeted weights mismatch")
    traces = []
    original_prompt = runner._run_single_prompt

    def observe(**kwargs: Any) -> dict[str, Any]:
        result = original_prompt(**kwargs)
        ids = result["generated_token_ids"]
        traces.append(
            {
                "generated_token_ids": ids,
                "generated_token_ids_sha256": hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
        return result

    with patch.object(runner, "_run_single_prompt", observe):
        quality = run_quality_benchmark(
            cfg, data, model=model, processor=processor, split=split, max_length=128, stride=64
        )
    cases = quality["instructions"]["results"]
    if len(cases) != 64 or len(traces) != 64:
        raise ValueError("missing instruction token traces")
    for case, trace in zip(cases, traces, strict=True):
        trace.update(id=case["id"], response_sha256=case["response_sha256"])
    result = {
        "status": "BF16_REFERENCE",
        "dataset": dataset,
        "split": split,
        "data_sha256": registered["sha256"],
        "source_identity": snapshot_identity(source),
        "quality": quality,
        "instruction_token_trace": traces,
        "untargeted_parameters": {"unchanged": True, **original_hash},
        "bundle_manifest_sha256": sha256_file(bundle / "manifest.json") if bundle else None,
        "elapsed_seconds": time.monotonic() - started,
        "final_test_opened": False,
        "evaluator_sha256": sha256_file(Path(__file__)),
    }
    if bundle is not None:
        assert baseline is not None
        control = json.loads(baseline.read_text(encoding="utf-8"))
        if control["split"] != split or control["data_sha256"] != registered["sha256"]:
            raise ValueError("BF16 split/data mismatch")
        for key in ("dataset_fingerprint", "protocol_fingerprint"):
            if control["quality"][key] != quality[key]:
                raise ValueError("BF16 evaluation protocol mismatch")
        gate = quality_gate(control["quality"]["summary"], quality["summary"])
        result.update(status="PASS_OPENED_SPLIT_ONLY" if gate["passed"] else "FAIL_QUALITY", quality_gate=gate)
    atomic_json(output, result)
    print(json.dumps({"status": result["status"], "dataset": dataset, "summary": quality["summary"]}), flush=True)
    return result
