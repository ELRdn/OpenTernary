import numpy as np
import pytest
import torch

from openternary.quant.rotation import fixed_signs_for_module, signed_hadamard_last_dim
from openternary.research.qwen_ternary import TernaryLinear, gptq_fit, projection_names, signs_hex, weighted_fit


def test_rotation_identity_float64_and_packed_sign_order():
    torch.manual_seed(42)
    x, weight = torch.randn(5, 256, dtype=torch.float64), torch.randn(7, 256, dtype=torch.float64)
    signs = fixed_signs_for_module("probe", 256, 42, torch.device("cpu"))
    torch.testing.assert_close(
        signed_hadamard_last_dim(x, 128, signs) @ signed_hadamard_last_dim(weight, 128, signs).T,
        x @ weight.T,
        rtol=1e-12,
        atol=1e-12,
    )
    decoded = [1 if int(char, 16) & (1 << bit) else -1 for char in signs_hex(signs) for bit in range(4)]
    assert decoded == signs.tolist()


def test_weighted_fit_exact_ternary_and_zero_groups():
    torch.manual_seed(42)
    codes = torch.randint(-1, 2, (3, 256), dtype=torch.int8)
    weight = codes.float() * torch.tensor([0.125, 3.0]).repeat_interleave(128)
    fitted, scales = weighted_fit(weight, torch.ones(256))
    torch.testing.assert_close(fitted, codes)
    torch.testing.assert_close(scales, torch.tensor([[0.125, 3.0]]).expand(3, 2))
    zero_codes, zero_scale = weighted_fit(torch.zeros_like(weight), torch.ones(256))
    assert not zero_codes.any() and not zero_scale.any()
    with pytest.raises(ValueError):
        weighted_fit(weight, torch.zeros(256))


def test_gptq_preserves_exact_ternary_and_validates_hessian():
    torch.manual_seed(42)
    original = torch.randint(-1, 2, (2, 256)).float() * 0.125
    codes, scales = gptq_fit(original, torch.eye(256))
    torch.testing.assert_close(codes.float() * scales.repeat_interleave(128, dim=1), original)
    with pytest.raises(ValueError):
        gptq_fit(original, torch.zeros(256, 256))
    hessian = torch.eye(256)
    hessian[0, 1] = 1e-7
    actual, scales = gptq_fit(original, hessian)
    torch.testing.assert_close(actual.float() * scales.repeat_interleave(128, dim=1), original)
    hessian[0, 1] = 0.01
    with pytest.raises(ValueError, match="symmetric"):
        gptq_fit(original, hessian)


def test_hard_linear_snapshot_matches_forward_and_backprop():
    torch.manual_seed(42)
    weight, x = torch.randn(3, 256) * 0.01, torch.randn(5, 256)
    codes, scales = weighted_fit(weight, torch.ones(256))
    layer = TernaryLinear(weight, codes, scales)
    result = layer(x)
    snapshot = layer.hard_snapshot()
    hard = snapshot["codes"].float() * snapshot["scales"].float().repeat_interleave(128, dim=1)
    torch.testing.assert_close(result, x @ hard.T)
    result.square().mean().backward()
    assert layer.weight.grad is not None and layer.weight.grad.abs().max() > 0
    assert layer.log_scale.grad is not None and layer.log_scale.grad.abs().max() > 0
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())
    assert len(projection_names(28)) == 196


def test_gptq_codes_are_not_discarded_by_qat_initialization():
    codes = torch.ones(2, 256, dtype=torch.int8)
    layer = TernaryLinear(torch.zeros(2, 256), codes, torch.ones(2, 2))
    torch.testing.assert_close(layer.hard_snapshot()["codes"], codes)


def test_protected_activation_quantization_is_ste_and_handles_zero():
    from openternary.research.qwen_deployed import activation_q8_k

    x = torch.zeros(2, 256, requires_grad=True)
    y = activation_q8_k(x)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    x = torch.arange(-128, 128, dtype=torch.float32).reshape(1, 256)
    quant = activation_q8_k(x)
    assert torch.isfinite(quant).all()
    assert (quant - x).abs().max() <= 128 / 127 / 2 + 1e-5


def test_gguf_rewrite_preserves_metadata_and_payloads(tmp_path):
    gguf = pytest.importorskip("gguf")
    from openternary.research.qwen_ternary import copy_gguf

    source, output = tmp_path / "source.gguf", tmp_path / "copy.gguf"
    writer = gguf.GGUFWriter(source, "qwen3")
    writer.add_string("test.string", "日本語")
    writer.add_array("test.array", [1, 2, 3])
    writer.add_tensor("probe.weight", np.zeros((2, 256), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    copy_gguf(source, output, {})
    result = gguf.GGUFReader(output)
    assert result.fields["test.string"].contents() == "日本語"
    assert result.fields["test.array"].contents() == [1, 2, 3]
    np.testing.assert_array_equal(result.tensors[0].data, np.zeros((2, 256)))
    interrupted = tmp_path / "resumed.gguf.incomplete"
    interrupted.write_bytes(b"interrupted")
    copy_gguf(source, tmp_path / "resumed.gguf", {})
    assert next(tmp_path.glob("resumed.gguf.incomplete.preserved-*")).read_bytes() == b"interrupted"
    with pytest.raises(ValueError, match="shape"):
        copy_gguf(
            source,
            tmp_path / "wrong.gguf",
            {"probe.weight": (np.zeros((1, 512), dtype=np.float32), gguf.GGMLQuantizationType.F32)},
        )
