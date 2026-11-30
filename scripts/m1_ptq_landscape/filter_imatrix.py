"""Write imatrix/imx_all_proj.gguf: imx_all.gguf restricted to the 205 projection entries (PREREGISTRATION_ADDENDUM_P3P4)."""

import re
import sys
from pathlib import Path

RUN = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001")
SRC = Path(
    r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\llama.cpp-c9064dded732d81f90b34e6b33d4fbd77cbfa058"
)
sys.path.insert(0, str(SRC / "gguf-py"))
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

PROJ = re.compile(r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight\.(in_sum2|counts)$")
src = GGUFReader(str(RUN / "imatrix" / "imx_all.gguf"))
out = RUN / "imatrix" / "imx_all_proj.gguf"
w = GGUFWriter(str(out), arch="imatrix")
w.kv_data[0].pop("general.architecture", None)
for name, field in src.fields.items():
    if name.startswith("GGUF."):
        continue
    vtype = field.types[0]
    if vtype == GGUFValueType.ARRAY:
        sub = field.types[1]
        val = [bytes(field.parts[i]).decode() if sub == GGUFValueType.STRING else field.parts[i][0] for i in field.data]
        w.add_key_value(name, val, vtype, sub_type=sub)
    elif vtype == GGUFValueType.STRING:
        w.add_key_value(name, bytes(field.parts[field.data[0]]).decode(), vtype)
    else:
        w.add_key_value(name, field.parts[field.data[0]][0], vtype)
kept = [t for t in src.tensors if PROJ.match(t.name)]
for t in kept:
    w.add_tensor(t.name, t.data.copy(), raw_shape=list(reversed([int(x) for x in t.shape])))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
entries = {t.name.rsplit(".", 1)[0] for t in kept}
assert len(entries) == 205 and len(kept) == 410, (len(entries), len(kept))
chk = GGUFReader(str(out))
assert {t.name for t in chk.tensors} == {t.name for t in kept}
for a, b in zip(sorted(kept, key=lambda t: t.name), sorted(chk.tensors, key=lambda t: t.name), strict=True):
    assert (a.data == b.data).all() and list(a.shape) == list(b.shape), a.name
print("entries", len(entries), "fields", [f for f in chk.fields if not f.startswith("GGUF.")])
