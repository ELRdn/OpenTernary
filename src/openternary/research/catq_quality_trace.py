"""Observe generated token IDs without changing the frozen quality protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from openternary.benchmark import runner
from openternary.benchmark.quality_runner import run_quality_benchmark
from openternary.config.schema import AppConfig


def quality_with_token_trace(
    config: AppConfig, data: Path, *, model: Any, processor: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Delegate all inference/scoring; retain tokens the existing runner discards."""
    original = runner._run_single_prompt
    traces: list[dict[str, Any]] = []

    def observe(**kwargs: Any) -> dict[str, Any]:
        result = original(**kwargs)
        tokens = result["generated_token_ids"]
        traces.append(
            {
                "generated_token_ids": tokens,
                "generated_token_ids_sha256": hashlib.sha256(
                    json.dumps(tokens, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "raw_output_text_sha256": hashlib.sha256(str(result["raw_output_text"]).encode("utf-8")).hexdigest(),
            }
        )
        if len(traces) % 8 == 0:
            print(json.dumps({"quality_prompts_completed": len(traces), "of": 64}), flush=True)
        return result

    with patch.object(runner, "_run_single_prompt", observe):
        quality = run_quality_benchmark(
            config, data, model=model, processor=processor, split="validation", max_length=128, stride=64
        )
    cases = quality["instructions"]["results"]
    if len(cases) != 64 or len(traces) != len(cases):
        raise ValueError("expected all 64 instruction token traces")
    for case, trace in zip(cases, traces, strict=True):
        trace["id"] = case["id"]
        trace["response_sha256"] = case["response_sha256"]
    return quality, traces
