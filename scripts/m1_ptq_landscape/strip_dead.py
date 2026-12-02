"""P7 amendment v2: drop the dead KV-shared-layer tensors from an S0/S2 reference GGUF.

Gemma 4 E2B layers 15-34 reuse K/V from earlier layers, so their attn_k / attn_v (and attn_k_norm) are never
read at runtime. The S1 checkpoint ships without them. Drop exactly the tensors absent from the S1 BF16 GGUF
(S2 keeps its untied output.weight) and assert nothing else is dropped. Metadata and all other tensor bytes
are copied unchanged. Logit equivalence is checked separately by scoring the stripped file against the
saved ref-logits (PPL equal, self-KL < 1e-6).

usage: python strip_dead.py IN.gguf OUT.gguf
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(
    0,
    r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\llama.cpp-c9064dded732d81f90b34e6b33d4fbd77cbfa058\gguf-py",
)
import gguf  # noqa: E402

S1 = Path(r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\gemma4-e2b-qat-bf16.gguf")
DEAD = re.compile(r"blk\.(\d+)\.(attn_k|attn_v|attn_k_norm)\.weight")


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    keep_names = {t.name for t in gguf.GGUFReader(str(S1)).tensors} | {"output.weight"}
    reader = gguf.GGUFReader(str(src))
    drop = [t.name for t in reader.tensors if t.name not in keep_names]
    for n in drop:
        m = DEAD.fullmatch(n)
        assert m and 15 <= int(m.group(1)) <= 34, f"unexpected tensor to drop: {n}"
    tensors = [t for t in reader.tensors if t.name in keep_names]
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(str(dst), arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)
    for t in tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    writer.close()
    log = {"source": str(src), "output": str(dst), "dropped": sorted(drop), "n_dropped": len(drop),
           "n_kept": len(tensors), "dropped_bytes": int(sum(t.n_bytes for t in reader.tensors if t.name in drop))}  # fmt: skip
    dst.with_suffix(".strip.json").write_text(json.dumps(log, indent=2) + "\n")
    print("STRIPPED", len(drop), "kept", len(tensors), flush=True)


if __name__ == "__main__":
    main()
