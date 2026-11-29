"""BF16-teacher calibration, GPTQ allocation and whole-model-loss ternary QAT."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from openternary.quant.rotation import fixed_signs_for_module, signed_hadamard_last_dim
from openternary.research.global_ternary.math import coarse_kl, coarse_teacher_distribution
from openternary.research.qwen_acceptance import instruction_gate
from openternary.research.qwen_codec import BLOCK_BYTES, BLOCK_WEIGHTS
from openternary.research.qwen_deployed import restore_gguf
from openternary.research.qwen_gguf import chat_ids, grade
from openternary.research.qwen_ternary import TernaryLinear, export_snapshots, gptq_fit, projection_names
from openternary.services.artifacts import file_hash
from openternary.utils.git import code_provenance


def write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def progress(stage: str, **values: object) -> None:
    print(json.dumps({"stage": stage, **values}), flush=True)


def qat_resume_inputs(
    source: Path,
    base: Path,
    allocation: Path,
    teacher: Path,
    data: Path,
    reference: Path,
    readiness: Path,
    reference_model: Path,
    config: dict,
    execution: dict,
) -> dict:
    files = {
        "base": base,
        "allocation": allocation / "allocation.json",
        "teacher": teacher / "manifest.json",
        "data": data / "data-manifest.json",
        "readiness": readiness,
        "reference_model": reference_model,
        "harness": Path(__file__),
        **{f"source/{p.name}": p for p in source.iterdir() if p.is_file()},
        **{f"reference/{name}": reference / name for name in ("instructions.json", "ppl-en.json", "ppl-ja.json")},
    }
    repo = Path(__file__).resolve().parents[3]
    return {
        "files": {key: file_hash(path) for key, path in files.items()},
        "code": code_provenance(),
        "scripts": {p.name: file_hash(p) for p in (repo / "scripts").glob("*qwen*.py")},
        "config": config,
        "execution": execution,
    }


def load_teacher(source: Path) -> Qwen3ForCausalLM:
    factory = cast(Callable[..., Qwen3ForCausalLM], AutoModelForCausalLM.from_pretrained)
    model = factory(
        str(source),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    cast(torch.nn.Module, model).to("cuda")
    model.eval()
    model.requires_grad_(False)
    return model


def calibration_key(module: str) -> str:
    if module.endswith(("self_attn.k_proj", "self_attn.v_proj")):
        return module.rsplit(".", 1)[0] + ".q_proj"
    if module.endswith("mlp.gate_proj"):
        return module.rsplit(".", 1)[0] + ".up_proj"
    return module


@torch.no_grad()
def capture_hessians(source: Path, documents: Path, output: Path) -> None:
    if output.exists():
        raise ValueError("fresh calibration output required")
    model = load_teacher(source)
    hessians, counts, handles = {}, {}, []
    for module in projection_names(model.config.num_hidden_layers):
        key = calibration_key(module)
        if key in hessians:
            continue
        columns = model.get_submodule(key).get_parameter("weight").shape[1]
        hessians[key] = torch.zeros(columns, columns, dtype=torch.float32, device="cuda")
        counts[key] = 0

        def hook(
            layer: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor, key: str = key
        ) -> None:
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            hessians[key].addmm_(x.T, x)
            counts[key] += len(x)

        handles.append(model.get_submodule(key).register_forward_hook(hook))
    rows = json.loads(documents.read_text(encoding="utf-8"))
    started = time.monotonic()
    for index, row in enumerate(rows):
        ids = torch.tensor([row["ids"]], device="cuda")
        model.model(input_ids=ids, use_cache=False)
        if index % 16 == 0:
            progress(
                "calibration",
                done=index + 1,
                total=len(rows),
                seconds=time.monotonic() - started,
                gpu_bytes=torch.cuda.max_memory_allocated(),
            )
    for handle in handles:
        handle.remove()
    save_file({name: (value / counts[name]).cpu().contiguous() for name, value in hessians.items()}, str(output))
    write(
        output.with_suffix(".json"),
        {
            "documents_sha256": file_hash(documents),
            "tokens": counts,
            "sha256": file_hash(output),
            "teacher": "original BF16",
            "seconds": time.monotonic() - started,
        },
    )


def source_weights(source: Path) -> dict[str, Path]:
    result = {}
    for shard in sorted(source.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            result.update(dict.fromkeys(tensors.keys(), shard))
    return result


@torch.no_grad()
def fit_allocate(
    source: Path,
    base: Path,
    hessians: Path,
    root: Path,
    *,
    rotated: bool,
    seed: int,
    max_bytes: int,
    iterations: int,
    damping: float,
) -> None:
    import gguf

    if root.exists():
        raise ValueError("fresh fitting directory required")
    root.mkdir(parents=True)
    configuration = json.loads((source / "config.json").read_text())
    modules = projection_names(configuration["num_hidden_layers"])
    shards = source_weights(source)
    encoded = {t.name: t for t in gguf.GGUFReader(base).tensors}
    scores = []
    started = time.monotonic()
    with safe_open(hessians, framework="pt", device="cpu") as statistics:
        for index, (module, name) in enumerate(modules.items()):
            with safe_open(shards[module + ".weight"], framework="pt", device="cpu") as weights:
                original = weights.get_tensor(module + ".weight").float().cuda()
            h = statistics.get_tensor(calibration_key(module)).cuda()
            protected = torch.from_numpy(gguf.dequantize(encoded[name].data, encoded[name].tensor_type).copy()).cuda()
            signs = None
            weight = original
            if rotated:
                signs = fixed_signs_for_module(module, original.shape[-1], seed, torch.device("cuda"))
                weight = signed_hadamard_last_dim(original, 128, signs)
                protected = signed_hadamard_last_dim(protected, 128, signs)
                h = signed_hadamard_last_dim(signed_hadamard_last_dim(h, 128, signs).T, 128, signs).T.contiguous()
            codes, scales = gptq_fit(weight, h, iterations=iterations, damping=damping)
            error = weight - codes.float() * scales.repeat_interleave(128, dim=1)
            before = weight - protected
            energy = float(((weight @ h) * weight).sum())
            delta = float(((error @ h) * error).sum() - ((before @ h) * before).sum()) / max(energy, 1e-30)
            destination = root / (name + ".safetensors")
            snapshot = {"codes": codes.cpu(), "scales": scales.half().cpu()}
            if signs is not None:
                snapshot["signs"] = signs.cpu()
            save_file(snapshot, str(destination))
            count = original.numel()
            scores.append(
                {
                    "module": module,
                    "name": name,
                    "parameters": count,
                    "incremental_relative_error": delta,
                    "saved_bytes": encoded[name].data.nbytes - count // BLOCK_WEIGHTS * BLOCK_BYTES,
                    "artifact_sha256": file_hash(destination),
                }
            )
            progress(
                "gptq",
                done=index + 1,
                total=len(modules),
                rotated=rotated,
                seed=seed,
                seconds=time.monotonic() - started,
            )
    total = sum(row["parameters"] for row in scores)
    selected, covered, size = [], 0, base.stat().st_size
    for row in sorted(scores, key=lambda r: r["incremental_relative_error"]):
        if row["saved_bytes"] <= 0:
            continue
        selected.append(row["name"])
        covered += row["parameters"]
        size -= row["saved_bytes"]
        if covered / total >= 0.5 and size <= max_bytes - 131072:
            break
    if covered / total < 0.5 or size > max_bytes - 131072:
        raise ValueError("no allocation fits coverage and size budget")
    metadata = {
        "status": "ALLOCATED_NOT_QUALITY_ACCEPTED",
        "seed": seed,
        "rotated": rotated,
        "hessians_sha256": file_hash(hessians),
        "base_sha256": file_hash(base),
        "selected": selected,
        "projection_parameters": total,
        "ternary_parameters": covered,
        "coverage": covered / total,
        "estimated_bytes_before_metadata": size,
        "max_bytes": max_bytes,
        "scores": scores,
        "iterations": iterations,
        "damping": damping,
    }
    write(root / "allocation.json", metadata)
    snapshots = {name: load_file(str(root / (name + ".safetensors"))) for name in selected}
    audit = export_snapshots(base, root / "initial.gguf", snapshots)
    if audit["file_bytes"] > max_bytes:
        raise ValueError("actual GGUF exceeds byte budget")
    write(root / "export-audit.json", audit)


@torch.no_grad()
def teacher_cache(
    source: Path,
    documents: Path,
    output: Path,
    *,
    top_k: int,
    temperature: float,
    completion_cap: int,
    minimum_fraction: float,
) -> None:
    inputs = {
        "source_documents_sha256": file_hash(documents),
        "temperature": temperature,
        "top_k": top_k,
        "completion_cap": completion_cap,
        "minimum_fraction": minimum_fraction,
        "source_files": {p.name: file_hash(p) for p in source.iterdir() if p.is_file()},
    }
    if output.exists():
        marker = output / "input.json"
        if not marker.exists() or json.loads(marker.read_text()) != inputs:
            raise ValueError("teacher resume inputs changed or lack a sealed input manifest")
    else:
        output.mkdir(parents=True)
        write(output / "input.json", inputs)
    model = load_teacher(source)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    rows = json.loads(documents.read_text(encoding="utf-8"))
    records, rejected = [], []
    started = time.monotonic()
    modes = ("raw", "nonthinking", "thinking")
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos)
    for index, row in enumerate(rows):
        filename = f"{index:05d}.safetensors"
        receipt = output / f"{index:05d}.json"
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record["id"] != row["id"] or file_hash(output / filename) != record["sha256"]:
                raise ValueError("completed teacher cache record changed")
            records.append(record)
            if record.get("rejection"):
                rejected.append(record["rejection"])
            continue
        mode = modes[index % 3]
        rejection = None
        ids = row["ids"]
        if mode != "raw":
            prompt = chat_ids(tokenizer, row, thinking=mode == "thinking")
            tokens = torch.tensor([prompt], device="cuda")
            generate = cast(Callable[..., torch.Tensor], model.generate)  # type: ignore[misc]
            generated = generate(input_ids=tokens, do_sample=False, max_new_tokens=completion_cap, use_cache=True)
            sequence = generated[0].tolist()
            text = tokenizer.decode(sequence[len(prompt) :], skip_special_tokens=False)
            complete = sequence[-1] in stop and (mode != "thinking" or "</think>" in text)
            if not complete or len(sequence) > 512:
                rejection = {"id": row["id"], "mode": mode, "complete": complete, "tokens": len(sequence)}
                rejected.append(rejection)
                mode = "raw"
            else:
                ids = sequence
        tokens = torch.tensor([ids], device="cuda")
        logits = model(input_ids=tokens, use_cache=False).logits[0, :-1].float()
        indices, probabilities, tail = coarse_teacher_distribution(logits, top_k=top_k, temperature=temperature)
        if (output / filename).exists():
            (output / filename).rename(output / (filename + f".orphan-{time.time_ns()}"))
        save_file(
            {
                "ids": tokens[0].cpu(),
                "indices": indices.to(torch.int32).cpu(),
                "probabilities": probabilities.cpu(),
                "tail": tail.cpu(),
            },
            str(output / filename),
        )
        records.append(
            {
                "id": row["id"],
                "language": row["language"],
                "mode": mode,
                "file": filename,
                "sha256": file_hash(output / filename),
                "rejection": rejection,
            }
        )
        write(receipt, records[-1])
        if index % 8 == 0:
            write(output / "progress.json", {"completed": len(records), "total": len(rows), "rejected": len(rejected)})
            progress(
                "teacher_cache",
                done=index + 1,
                total=len(rows),
                rejected=len(rejected),
                seconds=time.monotonic() - started,
            )
    counts = {mode: sum(r["mode"] == mode for r in records) for mode in modes}
    valid = all(counts[mode] / len(rows) >= minimum_fraction for mode in modes)
    write(
        output / "manifest.json",
        {
            "status": "FROZEN" if valid else "FAIL_FORMAT_COVERAGE",
            "source_documents_sha256": file_hash(documents),
            "temperature": temperature,
            "top_k": top_k,
            "records": records,
            "counts": counts,
            "rejected_teacher_completions": rejected,
        },
    )
    if not valid:
        raise ValueError("teacher completion formats have insufficient coverage; no QAT allowed")


class CpuAdamW:
    """FP32 CPU masters/moments; only the selected ternary latent weights/scales train."""

    def __init__(self, layers: dict[str, TernaryLinear], weight_lr: float, scale_lr: float):
        self.gpu = [parameter for layer in layers.values() for parameter in layer.parameters()]
        self.cpu = [torch.nn.Parameter(parameter.detach().cpu().clone()) for parameter in self.gpu]
        self.optimizer = torch.optim.AdamW(
            [{"params": self.cpu[0::2], "lr": weight_lr}, {"params": self.cpu[1::2], "lr": scale_lr}], weight_decay=0
        )

    def step(self, clip: float) -> float:
        for gpu, cpu in zip(self.gpu, self.cpu, strict=True):
            if gpu.grad is None or not torch.isfinite(gpu.grad).all():
                raise ValueError("nonfinite/missing selected projection gradient")
            cpu.grad = gpu.grad.detach().cpu()
        norm = float(torch.nn.utils.clip_grad_norm_(self.cpu, clip, error_if_nonfinite=True))
        self.optimizer.step()
        with torch.no_grad():
            for gpu, cpu in zip(self.gpu, self.cpu, strict=True):
                gpu.copy_(cpu.to(gpu.device))
                gpu.grad = None
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    def state_dict(self) -> dict:
        return {"masters": [p.detach() for p in self.cpu], "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for cpu, gpu, value in zip(self.cpu, self.gpu, state["masters"], strict=True):
                cpu.copy_(value)
                gpu.copy_(value.to(gpu.device))
        self.optimizer.load_state_dict(state["optimizer"])


def student_logits(model: Qwen3ForCausalLM, ids: torch.Tensor, sequence_length: int) -> torch.Tensor:
    if ids.ndim != 1 or not 2 <= len(ids) <= sequence_length:
        raise ValueError("training sequence must fit the fixed block length")
    tokens = F.pad(ids.unsqueeze(0), (0, sequence_length - len(ids)), value=model.config.pad_token_id or 0)
    mask = torch.arange(sequence_length, device=ids.device).unsqueeze(0) < len(ids)
    return cast(
        torch.Tensor, model(input_ids=tokens, attention_mask=mask, use_cache=False).logits[0, : len(ids) - 1].float()
    )


def build_student(
    source: Path, base: Path, allocation: Path, *, seed: int
) -> tuple[Qwen3ForCausalLM, dict[str, TernaryLinear]]:
    if torch.version.hip is not None and (
        any(
            os.environ.get(name) != "0"
            for name in ("TORCH_BLAS_PREFER_CUBLASLT", "TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT")
        )
        or str(torch.backends.cuda.preferred_blas_library()) != "_BlasBackend.Cublas"
    ):
        raise RuntimeError(
            "Qwen QAT requires rocBLAS/Tensile selected before importing torch; use the Qwen entry point"
        )
    # Fresh-process replay must select deterministic kernels before the first GPU operation.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((allocation / "allocation.json").read_text())
    if plan["seed"] != seed:
        raise ValueError("full-pipeline training seed must match the fitting initialization")
    if file_hash(base) != plan["base_sha256"]:
        raise ValueError("frozen base changed")
    factory = cast(Callable[..., Qwen3ForCausalLM], AutoModelForCausalLM.from_pretrained)
    model = factory(
        str(source), local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager"
    ).requires_grad_(False)
    source_map = source_weights(source)
    names = {native: module for module, native in projection_names(model.config.num_hidden_layers).items()}
    restore_gguf(model, base)
    layers = {}
    fitted_artifacts = Path(plan.get("fitted_artifact_directory", allocation))
    if not set(plan["selected"]) <= set(names):
        raise ValueError("allocation contains unknown projection tensors")
    for name in plan["selected"]:
        path = fitted_artifacts / (name + ".safetensors")
        expected = next(row["artifact_sha256"] for row in plan["scores"] if row["name"] == name)
        if file_hash(path) != expected:
            raise ValueError("fitted codes changed")
        snapshot = load_file(str(path))
        module = names[name]
        with safe_open(source_map[module + ".weight"], framework="pt", device="cpu") as weights:
            weight = weights.get_tensor(module + ".weight").float()
        if "signs" in snapshot:
            weight = signed_hadamard_last_dim(weight, 128, snapshot["signs"])
        layer = TernaryLinear(weight, snapshot["codes"], snapshot["scales"], snapshot.get("signs"))
        model.set_submodule(module, layer)
        layers[name] = layer
    cast(torch.nn.Module, model).to("cuda")
    if model.config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight.detach()
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, layers


@torch.no_grad()
def hard_dev(
    model: Qwen3ForCausalLM,
    layers: dict[str, TernaryLinear],
    data: Path,
    reference: Path,
    source: Path,
    generation: dict,
    *,
    eligible: bool,
) -> dict:
    """Actual hard dev loss; GPU generation is selection evidence, final scoring is native."""
    old = {name: layer.hardness for name, layer in layers.items()}
    for layer in layers.values():
        layer.hardness = 1.0
    model.eval()
    try:
        results: dict = {"scope": "GPU_HARD_DEV_SCREEN_NOT_NATIVE_ACCEPTANCE", "ppl": {}, "instructions": {}}
        rows = json.loads((data / "ppl-dev.json").read_text(encoding="utf-8"))
        for language in ("en", "ja"):
            losses, count = 0.0, 0
            for row in rows:
                if row["language"] != language:
                    continue
                tokens = torch.tensor([row["ids"]], device="cuda")
                logits = model(input_ids=tokens, use_cache=False).logits[0, :-1].float()
                losses += float(F.cross_entropy(logits, tokens[0, 1:], reduction="sum"))
                count += len(row["ids"]) - 1
            mean = losses / count
            baseline = json.loads((reference / f"ppl-{language}.json").read_text())["mean_nll"]
            results["ppl"][language] = {"mean_nll": mean, "ppl": math.exp(mean), "ratio": math.exp(mean - baseline)}
        results["worst_ppl_ratio"] = max(row["ratio"] for row in results["ppl"].values())
        # A PPL-failing candidate cannot pass; avoid long garbled generation during the ramp.
        if eligible and results["worst_ppl_ratio"] <= 1.02:
            tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
            cases = json.loads((data / "instruction-dev.json").read_text(encoding="utf-8"))
            eos = model.generation_config.eos_token_id
            stop = {eos} if isinstance(eos, int) else set(eos)
            for mode in ("nonthinking", "thinking"):
                records = []
                for seed in generation["seeds"]:
                    for row in cases:
                        torch.manual_seed(seed)
                        ids = chat_ids(tokenizer, row, thinking=mode == "thinking")
                        tokens = torch.tensor([ids], device="cuda")
                        generate = cast(Callable[..., torch.Tensor], model.generate)  # type: ignore[misc]
                        response = generate(input_ids=tokens, use_cache=True, do_sample=True, **generation[mode])[
                            0
                        ].tolist()[len(ids) :]
                        completed = response[-1] in stop
                        if completed:
                            response = response[:-1]
                        text = cast(str, tokenizer.decode(response, skip_special_tokens=False))
                        records.append(
                            {
                                "id": f"{row['id']}:{mode}:{seed}",
                                **grade(text, row["answers"], thinking=mode == "thinking", truncated=not completed),
                            }
                        )
                results["instructions"][mode] = records
            baseline_instructions = json.loads((reference / "instructions.json").read_text(encoding="utf-8"))
            results["instruction_screen"] = {
                mode: instruction_gate(baseline_instructions[mode]["records"], records)
                for mode, records in results["instructions"].items()
            }
            results["instruction_screen_pass"] = all(row["pass"] for row in results["instruction_screen"].values())
        else:
            results["instruction_status"] = "NOT_RUN_PPL_FAIL_OR_DEFERRED_UNTIL_END_OF_TRAINING"
            results["instruction_screen_pass"] = False
        return results
    finally:
        for name, layer in layers.items():
            layer.hardness = old[name]
        model.train()


def train(
    source: Path,
    base: Path,
    allocation: Path,
    teacher: Path,
    root: Path,
    config: dict,
    *,
    seed: int,
    checkpoint_every: int,
    dev_data: Path,
    reference: Path,
    dev_every: int,
    generation: dict,
    updates: int | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cache = json.loads((teacher / "manifest.json").read_text())
    if cache["status"] != "FROZEN":
        raise ValueError("frozen teacher provenance failed")
    if cache["temperature"] != config["temperature"] or cache["top_k"] != config["teacher_top_k"]:
        raise ValueError("teacher objective mismatch")
    for record in cache["records"]:
        if file_hash(teacher / record["file"]) != record["sha256"]:
            raise ValueError("teacher cache changed")
    model, layers = build_student(source, base, allocation, seed=seed)
    optimizer = CpuAdamW(layers, config["weight_lr"], config["scale_lr"])
    provenance = {
        "code": code_provenance(),
        "source_files": {p.name: file_hash(p) for p in source.iterdir() if p.is_file()},
        "allocation_sha256": file_hash(allocation / "allocation.json"),
        "teacher_manifest_sha256": file_hash(teacher / "manifest.json"),
        "config": config,
        "generation": generation,
        "dev_data_sha256": file_hash(dev_data / "data-manifest.json"),
        "reference_ppl_sha256": {language: file_hash(reference / f"ppl-{language}.json") for language in ("en", "ja")},
        "seed": seed,
    }
    provenance["runtime"] = {
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "blas": str(torch.backends.cuda.preferred_blas_library()),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "TORCH_BLAS_PREFER_CUBLASLT",
                "TORCH_BLAS_PREFER_HIPBLASLT",
                "ROCBLAS_USE_HIPBLASLT",
                "CUBLAS_WORKSPACE_CONFIG",
            )
        },
    }
    order_generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(cache["records"]), generator=order_generator).tolist()
    cursor, step = 0, 0
    pointer = root / "checkpoint.json"
    if pointer.exists():
        receipt = json.loads(pointer.read_text())
        path = root / receipt["file"]
        if file_hash(path) != receipt["sha256"]:
            raise ValueError("checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["provenance"] != provenance:
            changed = [key for key in provenance if state["provenance"].get(key) != provenance[key]]
            raise ValueError(f"resume provenance changed: {changed}")
        optimizer.load_state_dict(state["optimizer"])
        step, cursor, order = state["step"], state["cursor"], state["order"]
        order_generator.set_state(state["order_rng"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
    maximum = config["max_updates"] if updates is None else updates
    if not step <= maximum <= config["max_updates"] or maximum < 1:
        raise ValueError("invalid update interval")
    started = time.monotonic()
    attempt, resumed_from = time.time_ns(), step

    def save_hard(current_step: int) -> None:
        output = root / f"hard-{current_step}.gguf"
        if output.exists() and not output.with_suffix(".json").exists():
            output.rename(output.with_name(output.name + f".unreceipted-{time.time_ns()}"))
        if output.exists():
            existing = json.loads(output.with_suffix(".json").read_text())
            if existing["model_sha256"] != file_hash(output) or existing["provenance"] != provenance:
                raise ValueError("completed hard export changed")
            return
        snapshots = {name: layer.hard_snapshot() for name, layer in layers.items()}
        audit = export_snapshots(base, output, snapshots)
        if audit["file_bytes"] > json.loads((allocation / "allocation.json").read_text())["max_bytes"]:
            raise ValueError("hard QAT GGUF exceeds size budget")
        write(
            output.with_suffix(".json"),
            {
                "status": "EXPORTED_NOT_QUALITY_ACCEPTED",
                "provenance": provenance,
                "step": current_step,
                "hard_updates": max(0, current_step - config["soft_updates"]),
                "minimum_hard_updates_met": current_step - config["soft_updates"] >= config["minimum_hard_updates"],
                "model_sha256": file_hash(output),
                **audit,
            },
        )

    def evaluate_hard(current_step: int) -> None:
        eligible = current_step - config["soft_updates"] >= config["minimum_hard_updates"]
        path = root / f"dev-{current_step}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["provenance"] != provenance:
                raise ValueError("completed dev evaluation changed provenance")
        else:
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            try:
                result = hard_dev(
                    model,
                    layers,
                    dev_data,
                    reference,
                    source,
                    generation,
                    eligible=eligible and current_step == maximum,
                )
            finally:
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng)
            write(path, {"step": current_step, "eligible": eligible, "provenance": provenance, **result})
        if eligible:
            save_hard(current_step)
            previous = root / "best-hard.json"
            best = json.loads(previous.read_text()) if previous.exists() else None
            key = (not result["instruction_screen_pass"], result["worst_ppl_ratio"])
            if best is None or key < (not best["instruction_screen_pass"], best["worst_ppl_ratio"]):
                write(
                    previous,
                    {
                        "step": current_step,
                        "file": f"hard-{current_step}.gguf",
                        "instruction_screen_pass": result["instruction_screen_pass"],
                        "worst_ppl_ratio": result["worst_ppl_ratio"],
                    },
                )

    if step > 0 and (step % dev_every == 0 or step == maximum):
        evaluate_hard(step)
    while step < maximum:
        hardness = min(1.0, (step + 1) / config["soft_updates"])
        for layer in layers.values():
            layer.hardness = hardness
        losses, kls, nlls, target_count = [], [], [], 0
        for _ in range(config["accumulation"]):
            if cursor == len(order):
                order = torch.randperm(len(order), generator=order_generator).tolist()
                cursor = 0
            record = cache["records"][order[cursor]]
            cursor += 1
            sample = load_file(str(teacher / record["file"]), device="cuda")
            ids = sample["ids"]
            logits = student_logits(model, ids, config["sequence_length"])
            kl = coarse_kl(
                logits,
                sample["indices"].long(),
                sample["probabilities"],
                sample["tail"],
                temperature=config["temperature"],
            )
            nll = F.cross_entropy(logits, ids[1:])
            target_count += len(ids) - 1
            loss = kl + config["causal_nll_weight"] * nll
            if not torch.isfinite(loss):
                raise ValueError("nonfinite whole-model objective")
            (loss / config["accumulation"]).backward()
            losses.append(float(loss.detach()))
            kls.append(float(kl.detach()))
            nlls.append(float(nll.detach()))
            del logits, sample, loss, kl, nll
        norm = optimizer.step(config["grad_clip"])
        step += 1
        result = {
            "step": step,
            "hardness": hardness,
            "loss": sum(losses) / len(losses),
            "kl": sum(kls) / len(kls),
            "causal_nll": sum(nlls) / len(nlls),
            "gradient_norm": norm,
            "seconds": time.monotonic() - started,
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
            "attempt": attempt,
            "resumed_from": resumed_from,
            "scored_training_tokens": target_count,
        }
        with (root / "training.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(result) + "\n")
        progress("qat", **result)
        if step % checkpoint_every == 0 or step == maximum:
            previous_slot = json.loads(pointer.read_text())["file"] if pointer.exists() else None
            slot = "checkpoint-1.pt" if previous_slot == "checkpoint-0.pt" else "checkpoint-0.pt"
            temporary = root / (slot + ".tmp")
            torch.save(
                {
                    "provenance": provenance,
                    "step": step,
                    "cursor": cursor,
                    "order": order,
                    "order_rng": order_generator.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                    "optimizer": optimizer.state_dict(),
                },
                temporary,
            )
            temporary.replace(root / slot)
            write(pointer, {"file": slot, "sha256": file_hash(root / slot), "step": step})
        if step % dev_every == 0 or step == maximum:
            evaluate_hard(step)
    save_hard(step)
