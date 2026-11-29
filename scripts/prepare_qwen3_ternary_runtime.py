"""Make an audited private CPU llama.cpp fork without modifying the pinned source."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from validate_cli_gguf import ARCHIVE_SHA256, COMMIT, verify_source

CODEC = r"""
// Private OpenTernary format: the original 52-byte trit order and two G128 scales.
void quantize_row_ot_tq1_g128_ref(const float * GGML_RESTRICT x, block_ot_tq1_g128 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    for (int64_t b = 0; b < k/QK_K; ++b) {
        float codes[QK_K];
        for (int g = 0; g < 2; ++g) {
            float d = 0;
            for (int j = 0; j < 128; ++j) {
                const float v = x[b*256 + g*128+j];
                GGML_ASSERT(isfinite(v));
                d += fabsf(v)/128;
            }
            for (int it = 0; it < 12; ++it) {
                float numerator = 0, denominator = 0;
                for (int j = 0; j < 128; ++j) {
                    float v = x[b*256+g*128+j];
                    float q = d > 0 ? roundf(v/d) : 0;
                    q = MAX(-1.0f, MIN(1.0f, q));
                    numerator += v*q;
                    denominator += q*q;
                }
                d = denominator ? numerator/denominator : 0;
            }
            GGML_ASSERT(d <= 65504.0f);
            y[b].d[g] = GGML_FP32_TO_FP16(d);
            d = GGML_FP16_TO_FP32(y[b].d[g]);
            for (int j = 0; j < 128; ++j) {
                float q = d > 0 ? roundf(x[b*256+g*128+j]/d) : 0;
                codes[g*128+j] = MAX(-1.0f, MIN(1.0f, q));
            }
        }
        block_tq1_0 packed;
        quantize_row_tq1_0_ref(codes, &packed, 256);
        memcpy(y[b].qs, packed.qs, 48);
        memcpy(y[b].qh, packed.qh, 4);
    }
}

void dequantize_row_ot_tq1_g128(const block_ot_tq1_g128 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    for (int64_t b = 0; b < k/QK_K; ++b) {
        block_tq1_0 packed;
        memcpy(packed.qs, x[b].qs, 48);
        memcpy(packed.qh, x[b].qh, 4);
        packed.d = GGML_FP32_TO_FP16(1.0f);
        dequantize_row_tq1_0(&packed, y+b*256, 256);
        for (int j = 0; j < 256; ++j) {
            y[b*256+j] *= GGML_FP16_TO_FP32(x[b].d[j/128]);
        }
    }
}

size_t quantize_ot_tq1_g128(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    // shortcut: uniform reference fitting only, calibrated/GPTQ/QAT codes are exported directly by Python.
    (void) quant_weights;
    quantize_row_ot_tq1_g128_ref(src, dst, nrow*n_per_row);
    return nrow * ggml_row_size(GGML_TYPE_OT_TQ1_G128, n_per_row);
}
"""

DOT = r"""
// Reference FP32 activation dot: correctness before an optimized low-bit kernel.
void ggml_vec_dot_ot_tq1_g128_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1 && n % 256 == 0);
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_ot_tq1_g128 * x = vx;
    const float * y = vy;
    float sum = 0;
    for (int b = 0; b < n/256; ++b) {
        float values[256];
        dequantize_row_ot_tq1_g128(x+b, values, 256);
        for (int j = 0; j < 256; ++j) sum += values[j]*y[b*256+j];
    }
    *s = sum;
}
"""

ROTATE = r"""
static void ot_signed_h128(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * userdata) {
    const auto & signs = *static_cast<const std::vector<int8_t> *>(userdata);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_is_contiguous(src));
    const int64_t width = src->ne[0];
    GGML_ASSERT(width % 128 == 0 && signs.size() == (size_t) width);
    const int64_t rows = ggml_nelements(src)/width;
    const float * x = (const float *) src->data;
    float * y = (float *) dst->data;
    for (int64_t row = ith; row < rows; row += nth) {
        for (int64_t block = 0; block < width; block += 128) {
            float a[128];
            for (int j = 0; j < 128; ++j) a[j] = x[row*width+block+j]*signs[block+j];
            for (int stride = 1; stride < 128; stride *= 2) {
                for (int j = 0; j < 128; j += 2*stride) {
                    for (int k = 0; k < stride; ++k) {
                        float left = a[j+k], right = a[j+k+stride];
                        a[j+k] = left+right; a[j+k+stride] = left-right;
                    }
                }
            }
            for (int j = 0; j < 128; ++j) y[row*width+block+j] = a[j]/sqrtf(128.0f);
        }
    }
}
"""


REFERENCE_CACHE = r"""
    if (ot_reference_f32) {
        ggml_context_ptr cache_ctx(ggml_init({ggml_tensor_overhead()*(tensors_by_name.size()+1), nullptr, true}));
        if (!cache_ctx) throw std::bad_alloc();
        for (const auto & entry : tensors_by_name) {
            auto * src = entry.second;
            if (!ggml_is_quantized(src->type) && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) continue;
            if (!ggml_backend_buffer_is_host(src->buffer)) throw std::runtime_error("reference F32 weights require CPU-host storage");
            auto * dst = ggml_new_tensor_4d(cache_ctx.get(), GGML_TYPE_F32, src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
            ggml_set_name(dst, entry.first.c_str());
            ot_f32_weights[entry.first] = dst;
        }
        if (!ot_f32_weights.empty()) {
            auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu) throw std::runtime_error("reference F32 CPU backend missing");
            ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(cache_ctx.get(), ggml_backend_dev_buffer_type(cpu)));
            if (!buffer) throw std::bad_alloc();
            ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto & entry : tensors_by_name) {
                auto it = ot_f32_weights.find(entry.first);
                if (it == ot_f32_weights.end()) continue;
                auto * src = entry.second;
                auto * dst = it->second;
                auto to_float = ggml_get_type_traits(src->type)->to_float;
                for (int64_t row = 0; row < ggml_nrows(src); ++row) {
                    to_float((const char *)src->data+row*src->nb[1], (float *)dst->data+row*src->ne[0], src->ne[0]);
                }
            }
            LLAMA_LOG_INFO("%s: cached reference F32 weights = %.2f MiB\n", __func__, ggml_backend_buffer_get_size(buffer.get())/1048576.0);
            std::vector<ggml_backend_buffer_ptr> buffers;
            buffers.emplace_back(std::move(buffer));
            pimpl->ctxs_bufs.emplace_back(std::move(cache_ctx), std::move(buffers));
        }
    }
"""


def prepare(source: Path, destination: Path, *, update: bool = False) -> None:
    if (destination.exists() and not update) or source.resolve() == destination.resolve():
        raise ValueError("fork destination must not exist")
    if update:
        manifest = json.loads((destination.parent / "runtime-manifest.json").read_text())
        for name, hashes in manifest["files"].items():
            digest = hashlib.sha256((destination / name).read_bytes()).hexdigest()
            if digest != hashes["after"]:
                raise ValueError(f"refuse to overwrite modified fork file: {name}")
    originals: dict[str, str] = {}
    modified: dict[str, str] = {}

    def edit(name: str, old: str, new: str, *, all_matches: bool = False) -> None:
        text = modified.get(name)
        if text is None:
            text = (source / name).read_text(encoding="utf-8")
        if old not in text or (not all_matches and text.count(old) != 1):
            raise ValueError(f"pinned patch anchor mismatch: {name}: {old[:80]}")
        originals.setdefault(name, text)
        modified[name] = text.replace(old, new)

    edit(
        "ggml/include/ggml.h",
        "        GGML_TYPE_COUNT   = 43,",
        "        GGML_TYPE_OT_TQ1_G128 = 43, // private OpenTernary; requires this fork\n        GGML_TYPE_COUNT   = 44,",
    )
    edit(
        "ggml/src/ggml-common.h",
        "// 2.0625 bpw\ntypedef struct {\n    uint8_t qs[QK_K/4];",
        """// Private 1.75 bpw symmetric single-plane G128.
typedef struct {
    uint8_t qs[48];
    uint8_t qh[4];
    ggml_half d[2];
} block_ot_tq1_g128;
static_assert(sizeof(block_ot_tq1_g128) == 56, "wrong OT_TQ1_G128 block size");

// 2.0625 bpw
typedef struct {
    uint8_t qs[QK_K/4];""",
    )
    edit(
        "ggml/src/ggml-quants.h",
        "// Quantization\n",
        """GGML_API void quantize_row_ot_tq1_g128_ref(const float *, block_ot_tq1_g128 *, int64_t);
GGML_API void dequantize_row_ot_tq1_g128(const block_ot_tq1_g128 *, float *, int64_t);
GGML_API size_t quantize_ot_tq1_g128(const float *, void *, int64_t, int64_t, const float *);

// Quantization
""",
    )
    edit("ggml/src/ggml-quants.c", "void quantize_row_tq2_0_ref(", CODEC + "\nvoid quantize_row_tq2_0_ref(")
    edit(
        "ggml/src/ggml-quants.c",
        "        case GGML_TYPE_TQ1_0:",
        """        case GGML_TYPE_OT_TQ1_G128:
            {
                const block_ot_tq1_g128 * q = (const block_ot_tq1_g128 *) data;
                for (size_t i = 0; i < nb; ++i) {
                    for (int g = 0; g < 2; ++g) {
                        float d = GGML_FP16_TO_FP32(q[i].d[g]);
                        if (!validate_float(d, i) || d < 0) return false;
                        if (d == 0) {
                            block_tq1_0 unit;
                            float codes[256];
                            memcpy(unit.qs, q[i].qs, 48);
                            memcpy(unit.qh, q[i].qh, 4);
                            unit.d = GGML_FP32_TO_FP16(1.0f);
                            dequantize_row_tq1_0(&unit, codes, 256);
                            for (int j = g*128; j < (g+1)*128; ++j) {
                                if (codes[j] != 0) return false;
                            }
                        }
                    }
                }
            } break;
        case GGML_TYPE_TQ1_0:""",
    )
    edit(
        "ggml/src/ggml.c",
        "    [GGML_TYPE_TQ1_0] = {",
        """    [GGML_TYPE_OT_TQ1_G128] = {
        .type_name = "ot_tq1_g128", .blck_size = 256,
        .type_size = sizeof(block_ot_tq1_g128), .is_quantized = true,
        .to_float = (ggml_to_float_t) dequantize_row_ot_tq1_g128,
        .from_float_ref = (ggml_from_float_t) quantize_row_ot_tq1_g128_ref,
    },
    [GGML_TYPE_TQ1_0] = {""",
    )
    edit(
        "ggml/src/ggml.c",
        "        case GGML_TYPE_TQ1_0:   result =",
        "        case GGML_TYPE_OT_TQ1_G128: result = quantize_ot_tq1_g128(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n        case GGML_TYPE_TQ1_0:   result =",
    )
    edit(
        "ggml/src/ggml-cpu/quants.h",
        "void quantize_row_tq1_0(",
        "void ggml_vec_dot_ot_tq1_g128_f32(int, float *, size_t, const void *, size_t, const void *, size_t, int);\nvoid quantize_row_tq1_0(",
    )
    edit("ggml/src/ggml-cpu/quants.c", "void quantize_row_tq1_0(", DOT + "\nvoid quantize_row_tq1_0(")
    edit(
        "ggml/src/ggml-cpu/ggml-cpu.c",
        "    [GGML_TYPE_TQ1_0] = {",
        """    [GGML_TYPE_OT_TQ1_G128] = {
        .from_float = (ggml_from_float_t) quantize_row_ot_tq1_g128_ref,
        .vec_dot = ggml_vec_dot_ot_tq1_g128_f32,
        .vec_dot_type = GGML_TYPE_F32, .nrows = 1,
    },
    [GGML_TYPE_TQ1_0] = {""",
    )
    edit("ggml/src/ggml-cpu/ggml-cpu.c", '#include "quants.h"', '#include "quants.h"\n#include "ggml-quants.h"')
    edit(
        "ggml/src/ggml-cpu/ops.cpp",
        "        case GGML_TYPE_TQ1_0:",
        "        case GGML_TYPE_OT_TQ1_G128:\n        case GGML_TYPE_TQ1_0:",
        all_matches=True,
    )
    edit(
        "src/llama-quant.cpp",
        "        switch (target_type) {",
        """        if (target_type == GGML_TYPE_OT_TQ1_G128) {
            throw std::runtime_error("OT_TQ1_G128 does not permit shape fallback");
        }
        switch (target_type) {""",
    )
    edit(
        "gguf-py/gguf/constants.py",
        "    TQ1_0   = 34",
        "    OT_TQ1_G128 = 43  # private OpenTernary wire format\n    TQ1_0   = 34",
    )
    edit(
        "gguf-py/gguf/constants.py",
        "    GGMLQuantizationType.TQ1_0:",
        "    GGMLQuantizationType.OT_TQ1_G128: (256, 56),\n    GGMLQuantizationType.TQ1_0:",
    )
    edit(
        "src/llama-model.h",
        "struct llama_model {",
        "struct llama_model {\n    bool ot_reference_f32 = false;\n    std::map<std::string, ggml_tensor *> ot_f32_weights;\n    std::map<std::string, std::vector<int8_t>> ot_rotation_signs;",
    )
    edit(
        "src/llama-graph.h",
        "struct llm_graph_context {",
        "struct llm_graph_context {\n    bool ot_reference_f32 = false;\n    const std::map<std::string, ggml_tensor *> * ot_f32_weights = nullptr;\n    const std::map<std::string, std::vector<int8_t>> * ot_rotation_signs = nullptr;",
    )
    edit(
        "src/llama-graph.cpp",
        "ggml_tensor * llm_graph_context::build_lora_mm(\n",
        ROTATE + "\nggml_tensor * llm_graph_context::build_lora_mm(\n",
    )
    edit(
        "src/llama-graph.cpp",
        "    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);",
        """    if (ot_rotation_signs) {
        auto it = ot_rotation_signs->find(w->name);
        if (it != ot_rotation_signs->end()) {
            GGML_ASSERT(loras->empty());
            cur = ggml_map_custom1(ctx0, ggml_cont(ctx0, cur), ot_signed_h128, GGML_N_TASKS_MAX,
                    const_cast<std::vector<int8_t> *>(&it->second));
        }
    }
    ggml_tensor * deployed_w = w;
    if (ot_reference_f32 && w->type != GGML_TYPE_F32) {
        auto it = ot_f32_weights->find(w->name);
        deployed_w = it != ot_f32_weights->end() ? it->second : ggml_cast(ctx0, w, GGML_TYPE_F32);
    }
    ggml_tensor * res = ggml_mul_mat(ctx0, deployed_w, cur);""",
    )
    edit(
        "src/models/qwen3.cpp",
        "void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {",
        """void llama_model_qwen3::load_arch_tensors(llama_model_loader & ml) {
    // Store packed sign bytes in GGUF metadata; never regenerate a PRNG sequence.
    for (int k = 0; k < gguf_get_n_kv(ml.metadata); ++k) {
        const std::string key = gguf_get_key(ml.metadata, k);
        const std::string prefix = "openternary.rotation.";
        if (key.compare(0, prefix.size(), prefix) != 0) continue;
        if (gguf_get_kv_type(ml.metadata, k) != GGUF_TYPE_STRING) throw std::runtime_error("invalid rotation metadata type");
        std::string hex = gguf_get_val_str(ml.metadata, k);
        std::string name = key.substr(prefix.size());
        auto * tensor = ml.get_tensor_meta(name.c_str());
        if (!tensor || tensor->ne[0] % 128 || hex.size()*4 != (size_t) tensor->ne[0]) throw std::runtime_error("rotation width mismatch");
        auto & signs = ot_rotation_signs[name];
        for (char c : hex) {
            int digit = c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 : -1;
            if (digit < 0) throw std::runtime_error("invalid packed rotation signs");
            for (int bit = 0; bit < 4; ++bit) signs.push_back((digit >> bit) & 1 ? 1 : -1);
        }
    }""",
    )
    edit(
        "src/models/qwen3.cpp",
        "    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);",
        """    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    std::string reference;
    if (ml.get_key("openternary.reference_f32", reference, false)) {
        if (reference != "v1") throw std::runtime_error("unsupported reference arithmetic version");
        ot_reference_f32 = true;
    }""",
    )
    edit(
        "src/llama-model.cpp",
        "make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host)",
        "make_cpu_buft_list(devices, params.use_extra_bufts && !ot_reference_f32, params.no_host)",
    )
    edit(
        "src/llama-model.cpp",
        '#include "llama-model.h"',
        '#include "llama-model.h"\n#include "../ggml/src/ggml-impl.h"',
    )
    edit(
        "src/llama-model.cpp",
        "    return true;\n}\n\nggml_tensor * llama_model_base::create_tensor",
        REFERENCE_CACHE + "\n    return true;\n}\n\nggml_tensor * llama_model_base::create_tensor",
    )
    edit(
        "src/models/qwen3.cpp",
        "    const int64_t n_embd_head =",
        "    ot_rotation_signs = &model.ot_rotation_signs;\n    ot_f32_weights = &model.ot_f32_weights;\n    ot_reference_f32 = model.ot_reference_f32;\n    const int64_t n_embd_head =",
    )
    edit(
        "src/llama-context.cpp",
        "    if (params.n_batch == 0 && params.n_ubatch == 0) {",
        """    if (model->ot_reference_f32) {
        params.type_k = GGML_TYPE_F32;
        params.type_v = GGML_TYPE_F32;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    if (params.n_batch == 0 && params.n_ubatch == 0) {""",
    )
    # Explicit opt-in; preserve the unchanged converter as the original IQ3_M control.
    edit(
        "conversion/qwen.py",
        "    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:\n        if self.is_rerank:",
        """    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        import os
        if (os.environ.get("OPENTERNARY_SHARED_QWEN3") == "1" and not self.is_rerank
                and self.hparams.get("architectures") == ["Qwen3ForCausalLM"]
                and self.hparams.get("tie_word_embeddings", False) and name == "lm_head.weight"):
            return
        if self.is_rerank:""",
    )
    diff = []
    hashes = {}
    verify_source(source)
    source_files = {}
    with tarfile.open(source.parent / "llama.cpp.tar.gz") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            name = Path(entry.name).relative_to(f"llama.cpp-{COMMIT}").as_posix()
            stream = archive.extractfile(entry)
            assert stream is not None
            canonical = hashlib.sha256(stream.read()).hexdigest()
            if update:
                expected = manifest["files"].get(name, {}).get("after", canonical)
                actual = hashlib.sha256((destination / name).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"generated fork changed outside patch: {name}")
            source_files[name] = hashlib.sha256(modified[name].encode()).hexdigest() if name in modified else canonical
    if not update:
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "__pycache__", "build"))
    for name, before in sorted(originals.items()):
        after = modified[name]
        if (destination / name).read_text(encoding="utf-8") != after:
            (destination / name).write_text(after, encoding="utf-8", newline="\n")
        diff.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{name}", f"b/{name}"))
        hashes[name] = {
            "before": hashlib.sha256(before.encode()).hexdigest(),
            "after": hashlib.sha256(after.encode()).hexdigest(),
        }
    (destination.parent / "runtime.patch").write_text("".join(diff), encoding="utf-8", newline="\n")
    (destination.parent / "runtime-manifest.json").write_text(
        json.dumps(
            {"commit": COMMIT, "archive_sha256": ARCHIVE_SHA256, "files": hashes, "source_files": source_files},
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--update", action="store_true", help="only update an unchanged previously generated fork")
    args = parser.parse_args()
    prepare(args.source, args.destination, update=args.update)


if __name__ == "__main__":
    main()
