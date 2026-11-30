"""P7 S2: decode the Gemma 4 mobile-QAT checkpoint (quant_method "gemma") to float32 HF safetensors, text only.

W = unpack(int) * scale in float32. Independent numpy unpacking, checked against transformers'
gemma_quant unpack functions on every quantized tensor (max abs diff must be 0). Activation / KV-cache
scales are dropped (llama.cpp runs weights only). Run with D:/VibeCoding/OpenTernary/.venv (torch cpu,
transformers 5.15.1).
"""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.integrations.gemma_quant import _unpack_int2, _unpack_int4

SRC = Path(r"E:\OpenTernary\models\gemma-4-E2B-it-qat-mobile-transformers@dd693ff4")
STD = Path(r"E:\OpenTernary\models\gemma-4-E2B-it@4adf1574\model.safetensors")
OUT = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p7-qat\s2\hf-f32")
DROP = ("input_activation_scale", "output_activation_scale", "k_cache_scale", "v_cache_scale")


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    p = packed.astype(np.uint8)
    if bits == 2:
        v = np.stack([(p >> s) & 3 for s in (0, 2, 4, 6)], axis=-1).astype(np.int8) - 2
    else:
        v = np.stack([p & 15, p >> 4], axis=-1).astype(np.int8) - 8
    return v.reshape(p.shape[0], -1)


def check(packed: np.ndarray, bits: int, width: int, mine: np.ndarray) -> None:
    fn = _unpack_int2 if bits == 2 else _unpack_int4
    ref = fn(torch.from_numpy(packed), width).numpy()
    assert ref.shape == mine.shape and np.array_equal(ref, mine), "unpack mismatch vs transformers"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with safe_open(STD, "pt") as s:
        std_shape = {k: tuple(s.get_slice(k).get_shape()) for k in s.keys()}  # noqa: SIM118 (safe_open is not iterable)
    f = safe_open(SRC / "model.safetensors", "pt")

    def get(name: str) -> np.ndarray:
        t = f.get_tensor(name)
        return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()

    keys = [k for k in f.keys() if "language_model" in k or k.startswith("lm_head")]  # noqa: SIM118
    keyset = set(keys)
    shards: dict[str, dict[str, torch.Tensor]] = {"ple": {}, "rest": {}}
    log: dict[str, dict] = {}
    for k in sorted(keys):
        if k.endswith(DROP) or k.endswith(("weight_scale", "embedding_scale")):
            continue
        if k.endswith(".weight") and k[: -len("weight")] + "weight_scale" in keyset:
            q = get(k)
            scale = get(k[: -len("weight")] + "weight_scale").astype(np.float32)
            name = k
            if q.dtype == np.int8:
                bits, ints = 8, q
            else:
                target = std_shape.get(k)
                if target is None and k == "lm_head.weight":
                    target = std_shape["model.language_model.embed_tokens.weight"]
                bits = {4: 2, 2: 4}[target[1] // q.shape[1]]
                ints = unpack(q, bits)
                check(q, bits, target[1], ints)
            w = ints.astype(np.float32) * scale
        elif k.endswith("embedding_quantized"):
            q = get(k)
            scale = get(k[: -len("embedding_quantized")] + "embedding_scale").astype(np.float32)
            name = k[: -len("embedding_quantized")] + "weight"
            target = std_shape[name]
            bits = {4: 2, 2: 4}[target[1] // q.shape[1]]
            ints = unpack(q, bits)
            check(q, bits, target[1], ints)
            w = ints.astype(np.float32) * np.repeat(scale, target[1] // scale.shape[1], axis=1)
        else:
            t = get(k)
            name, bits, w = k, None, t.astype(np.float32)
        if name in std_shape and name != "lm_head.weight":
            assert tuple(w.shape) == std_shape[name], (name, w.shape, std_shape[name])
        log[name] = {"source": k, "bits": bits, "shape": list(w.shape)}
        shards["ple" if "embed_tokens_per_layer" in name else "rest"][name] = torch.from_numpy(np.ascontiguousarray(w))
        print(name, bits, w.shape, flush=True)
    assert "lm_head.weight" in shards["rest"], "untied lm_head missing"
    index = {"metadata": {}, "weight_map": {}}
    for i, tensors in enumerate(shards.values(), 1):
        fn = f"model-{i:05d}-of-00002.safetensors"
        save_file(tensors, str(OUT / fn), metadata={"format": "pt"})
        index["weight_map"].update(dict.fromkeys(tensors, fn))
        tensors.clear()
    (OUT / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["architectures"] = ["Gemma4ForConditionalGeneration"]
    cfg["dtype"] = "float32"
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy2(SRC / fn, OUT / fn)
    (OUT.parent / "DECODE_LOG.json").write_text(json.dumps(log, indent=2) + "\n")
    print("DECODED", len(log), flush=True)


if __name__ == "__main__":
    main()
