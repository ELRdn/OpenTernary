import io
from types import SimpleNamespace

import pytest
import torch

from openternary.research.qwen_gguf import chat_ids
from openternary.research.qwen_ternary import TernaryLinear, weighted_fit
from openternary.research.qwen_training import CpuAdamW, calibration_key, qat_resume_inputs, student_logits


def test_cpu_adamw_multi_layer_checkpoint_replay():
    def create():
        torch.manual_seed(42)
        layers = {}
        for name, rows in (("first", 256), ("second", 4)):
            weight = torch.randn(rows, 256) * 0.01
            codes, scales = weighted_fit(weight, torch.ones(256))
            layers[name] = TernaryLinear(weight, codes, scales)
        return layers, CpuAdamW(layers, 2e-5, 2e-4)

    x = torch.arange(512).float().reshape(2, 256) / 512

    def update(layers, optimizer):
        output = layers["second"](layers["first"](x))
        loss = output.square().mean()
        loss.backward()
        optimizer.step(1)
        return float(loss.detach())

    layers, optimizer = create()
    expected_losses = [update(layers, optimizer) for _ in range(4)]
    expected = [p.clone() for p in optimizer.cpu]
    layers, optimizer = create()
    losses = [update(layers, optimizer) for _ in range(2)]
    checkpoint = io.BytesIO()
    torch.save(optimizer.state_dict(), checkpoint)
    layers, optimizer = create()
    checkpoint.seek(0)
    optimizer.load_state_dict(torch.load(checkpoint, weights_only=True))
    losses.extend(update(layers, optimizer) for _ in range(2))
    assert losses == expected_losses
    assert all(torch.equal(a, b) for a, b in zip(expected, optimizer.cpu, strict=True))
    assert calibration_key("model.layers.2.self_attn.k_proj") == "model.layers.2.self_attn.q_proj"
    assert calibration_key("model.layers.2.mlp.gate_proj") == "model.layers.2.mlp.up_proj"


def test_chat_template_is_rendered_before_tokenization():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["tokenize"] is False
            assert kwargs["enable_thinking"] is True
            return "rendered chat"

        def __call__(self, text, **kwargs):
            assert text == "rendered chat" and kwargs["add_special_tokens"] is False
            return {"input_ids": [1, 2, 3]}

    row = {"language": "en", "text": "text", "question": "question"}
    assert chat_ids(Tokenizer(), row, thinking=True) == [1, 2, 3]


def test_student_requires_deterministic_kernels_before_loading(tmp_path, monkeypatch):
    import json

    from openternary.research import qwen_training
    from openternary.services.artifacts import file_hash

    base = tmp_path / "base.gguf"
    base.write_bytes(b"base")
    (tmp_path / "allocation.json").write_text(json.dumps({"seed": 42, "base_sha256": file_hash(base)}))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    def load(*args, **kwargs):
        import os

        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        raise RuntimeError("loading reached")

    monkeypatch.setattr(qwen_training.AutoModelForCausalLM, "from_pretrained", load)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        with pytest.raises(RuntimeError, match="loading reached"):
            qwen_training.build_student(tmp_path, base, tmp_path, seed=42)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_fixed_block_padding_does_not_score_padding_or_misalign_targets():
    class Model:
        config = SimpleNamespace(pad_token_id=0)

        def __call__(self, *, input_ids, attention_mask, use_cache):
            assert input_ids.shape == (1, 512) and not use_cache
            assert attention_mask.sum() == 3
            assert input_ids[0, :3].tolist() == [1, 2, 3]
            assert not input_ids[0, 3:].any()
            return SimpleNamespace(logits=torch.ones(1, 512, 4))

    assert student_logits(Model(), torch.tensor([1, 2, 3]), 512).shape == (2, 4)
    with pytest.raises(ValueError):
        student_logits(Model(), torch.zeros(513, dtype=torch.long), 512)


@pytest.mark.parametrize("script", ["run_qwen3_iq3_ternary.py", "preflight_qwen3_qat.py"])
def test_qat_entrypoints_select_tensile_before_importing_torch(script, monkeypatch):
    import ast
    import os
    from pathlib import Path

    variables = ("TORCH_BLAS_PREFER_CUBLASLT", "TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT")
    for name in variables:
        monkeypatch.delenv(name, raising=False)
    path = Path(__file__).parents[1] / "scripts" / script
    module = ast.parse(path.read_text())
    first_torch = next(
        i
        for i, node in enumerate(module.body)
        if isinstance(node, ast.Import) and any(a.name == "torch" for a in node.names)
    )
    exec(compile(ast.Module(body=module.body[:first_torch], type_ignores=[]), str(path), "exec"), {})
    assert all(os.environ[name] == "0" for name in variables)


@pytest.mark.parametrize(
    "failure", ["TORCH_BLAS_PREFER_CUBLASLT", "TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT", "backend"]
)
def test_qat_refuses_unconfigured_rocm_before_loading(tmp_path, monkeypatch, failure):
    from openternary.research import qwen_training

    for name in ("TORCH_BLAS_PREFER_CUBLASLT", "TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT"):
        monkeypatch.setenv(name, "1" if name == failure else "0")
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(
        torch.backends.cuda,
        "preferred_blas_library",
        lambda: "_BlasBackend.Cublaslt" if failure == "backend" else "_BlasBackend.Cublas",
    )
    with pytest.raises(RuntimeError, match="before importing torch"):
        qwen_training.build_student(tmp_path, tmp_path, tmp_path, seed=42)


def test_resume_audit_detects_moment_and_dtype_changes():
    import importlib.util
    from copy import deepcopy
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "resume_audit", Path(__file__).parents[1] / "scripts/audit_qwen3_qat_resume.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    left = {"optimizer": {"moment": torch.tensor([1.0, 2.0])}, "cursor": 8, "order": [1, 0]}
    right = deepcopy(left)
    assert module.equal(left, right)
    right["optimizer"]["moment"][0] += 1e-6
    assert not module.equal(left, right)
    right = deepcopy(left)
    right["optimizer"]["moment"] = right["optimizer"]["moment"].double()
    assert not module.equal(left, right)


def test_resume_audit_binds_weights_teacher_allocation_and_recipe(tmp_path):
    source, allocation, teacher, data, reference = [
        tmp_path / name for name in ("source", "allocation", "teacher", "data", "reference")
    ]
    for path in (source, allocation, teacher, data, reference):
        path.mkdir()
    base, readiness = tmp_path / "base.gguf", tmp_path / "readiness.json"
    inputs = [
        base,
        readiness,
        source / "model.safetensors",
        source / "config.json",
        allocation / "allocation.json",
        teacher / "manifest.json",
        data / "data-manifest.json",
        reference / "instructions.json",
        reference / "ppl-en.json",
        reference / "ppl-ja.json",
    ]
    for path in inputs:
        path.write_text("original")
    args = (source, base, allocation, teacher, data, reference, readiness, base)
    frozen = qat_resume_inputs(*args, {"seed": 42}, {"temperature": 2})
    assert "research/qwen_ternary.py" in frozen["code"]["package_files"]
    assert "quant/rotation.py" in frozen["code"]["package_files"]
    assert "audit_qwen3_qat_resume.py" in frozen["scripts"]
    assert frozen == qat_resume_inputs(*args, {"seed": 42}, {"temperature": 2})
    for path in inputs:
        path.write_text("changed")
        assert frozen != qat_resume_inputs(*args, {"seed": 42}, {"temperature": 2})
        path.write_text("original")
    assert frozen != qat_resume_inputs(*args, {"seed": 43}, {"temperature": 2})
    assert frozen != qat_resume_inputs(*args, {"seed": 42}, {"temperature": 3})


def test_resume_audit_refuses_unsealed_or_changed_execution_directory(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "audit_seal", Path(__file__).parents[1] / "scripts/audit_qwen3_qat_resume.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.seal_inputs(tmp_path, {"code": "v1", "teacher": "original"})
    module.seal_inputs(tmp_path, {"code": "v1", "teacher": "original"})
    with pytest.raises(ValueError, match="inputs/code changed"):
        module.seal_inputs(tmp_path, {"code": "v2", "teacher": "original"})
    (tmp_path / "inputs.json").unlink()
    (tmp_path / "old-checkpoint.pt").write_bytes(b"prior run")
    with pytest.raises(ValueError, match="unsealed"):
        module.seal_inputs(tmp_path, {"code": "v2", "teacher": "original"})
