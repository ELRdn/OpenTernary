"""M1 P3: comparison A (only the 205 projections change; everything else byte-identical to noimx Q4_K_M).

Per PREREGISTRATION.json + PREREGISTRATION_ADDENDUM_P3P4.json. Per arm: llama-quantize --tensor-type-file
-> per-tensor sha256 check of every non-projection tensor vs the base -> KL scorer (en, ja) -> llama-bench
-> delete GGUF. Resumable: an arm with ARM.json is skipped. Invalid arms are recorded, never re-tried.
"""

import collections
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p2-ladder")
from run_p2 import BF16, BIN, ENV, RUN, SCORER, GGUFReader, run, sha256  # noqa: E402

ROOT = RUN / "p3-compA"
BASE = RUN / "kept-gguf" / "noimx-Q4_K_M.gguf"
IMX = RUN / "imatrix" / "imx_all_proj.gguf"
IMX_SHA = "a71eafa7b5f2c85195c3f76ec3d3b5d361c55e0ffcd153824fabd22081eccce2"
PRE = json.loads((RUN / "PREREGISTRATION.json").read_text(encoding="utf-8"))["arms"]["comparison_a_projection_only"]
ADD = json.loads((RUN / "PREREGISTRATION_ADDENDUM_P3P4.json").read_text(encoding="utf-8"))["p3_comparison_a"]
PROJ = re.compile(PRE["projection_regex"])
KINDS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
TYPES = PRE["types"] + ADD["added_types"]
NO_IMATRIX_ONLY = {"TQ1_0", "TQ2_0"}
ALSO_NOIMATRIX = {"Q4_K", "Q4_0", "Q8_0"}


def tensor_hashes(path: Path) -> dict[str, dict]:
    reader = GGUFReader(str(path))
    out = {
        t.name: {
            "type": t.tensor_type.name,
            "bytes": int(t.n_bytes),
            "sha256": hashlib.sha256(t.data.tobytes()).hexdigest(),
        }
        for t in reader.tensors
    }
    del reader
    return out


def base_hashes() -> dict[str, dict]:
    cache = ROOT / "BASE_TENSOR_SHA256.json"
    if not cache.exists():
        h = tensor_hashes(BASE)
        assert sum(1 for n in h if PROJ.match(n)) == PRE["projection_count"]
        assert sum(v["bytes"] for n, v in h.items() if PROJ.match(n)) == PRE["projection_bytes_at_q4_k_m"]
        assert sum(v["bytes"] for n, v in h.items() if not PROJ.match(n)) == PRE["non_projection_bytes_at_q4_k_m"]
        cache.write_text(json.dumps({"base": str(BASE), "tensors": h}, indent=1) + "\n", encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))["tensors"]


def arm(series: str, qtype: str, base: dict[str, dict]) -> None:
    name = f"A-{series}-{qtype}"
    d = ROOT / "arms" / name
    if (d / "ARM.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    out = RUN / "work" / f"{name}.gguf"
    out.parent.mkdir(exist_ok=True)
    ttf = d / "tensor_types.txt"
    ttf.write_text("".join(rf"^blk\.\d+\.{k}\.weight$={qtype}" + "\n" for k in KINDS), encoding="utf-8")
    record = {
        "arm": name,
        "comparison": "A",
        "series": series,
        "type": qtype,
        "imatrix": None if series == "noimx" else "imatrix/imx_all_proj.gguf",
    }
    cmd = [str(BIN / "llama-quantize.exe"), "--tensor-type-file", str(ttf)]
    if series != "noimx":
        cmd += ["--imatrix", str(IMX)]
    cmd += [str(BF16), str(out), "Q4_K_M", "12"]
    record["quantize_command"] = " ".join(cmd)
    t = time.time()
    rc = run(cmd, d / "quantize.log")
    record["quantize_seconds"] = round(time.time() - t, 1)
    if rc != 0 or not out.exists():
        record["status"] = "QUANTIZE_FAILED"
        record["log_tail"] = (d / "quantize.log").read_text(encoding="utf-8", errors="replace")[-1500:]
        out.unlink(missing_ok=True)
        (d / "ARM.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(name, record["status"], flush=True)
        return
    record["bytes"] = out.stat().st_size
    record["sha256"] = sha256(out)
    h = tensor_hashes(out)
    mismatch = sorted(n for n, v in base.items() if not PROJ.match(n) and h.get(n) != v)
    extra = sorted(set(h) - set(base))
    proj = {n: v for n, v in h.items() if PROJ.match(n)}
    record["non_projection_identical"] = not mismatch and not extra
    record["non_projection_mismatch"] = mismatch[:20]
    record["projection_bytes"] = sum(v["bytes"] for v in proj.values())
    record["non_projection_bytes"] = sum(v["bytes"] for n, v in h.items() if not PROJ.match(n))
    record["projection_types"] = dict(collections.Counter(v["type"] for v in proj.values()))
    record["projection_type_by_kind"] = {
        k: dict(collections.Counter(v["type"] for n, v in proj.items() if n.endswith(f".{k}.weight"))) for k in KINDS
    }
    record["projection_fallbacks"] = sorted(n for n, v in proj.items() if v["type"] != qtype)
    if not record["non_projection_identical"]:
        record["status"] = "INVALID_NON_PROJECTION_MISMATCH"
        out.unlink(missing_ok=True)
        (d / "ARM.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(name, record["status"], len(mismatch), flush=True)
        return
    record["status"] = "COMPLETE"
    for language in ("en", "ja"):
        ids = RUN / "p1-dev" / f"ids_{language}.txt"
        ref = RUN / "ref-logits" / f"bf16_{language}.otlg"
        with (d / f"{language}.json").open("w") as f, (d / f"{language}.log").open("w") as err:
            rc = subprocess.run(
                [str(SCORER), str(out), str(ids), "--ref", str(ref), str(d / f"{language}.tokens.f32")],
                stdout=f,
                stderr=err,
                env=ENV,
            ).returncode
        if rc != 0:
            record["status"] = f"SCORE_FAILED_{language}"
            break
        s = json.loads((d / f"{language}.json").read_text())
        record[language] = {
            k: s[k] for k in ("scored_tokens", "ppl", "kl_mean", "kl_median", "kl_p99", "kl_max", "top1_agreement")
        }
    if record["status"] == "COMPLETE":
        record["kl_primary"] = (record["en"]["kl_mean"] + record["ja"]["kl_mean"]) / 2
        with (d / "bench.json").open("w") as f, (d / "bench.log").open("w") as err:
            bench_cmd = [
                str(BIN / "llama-bench.exe"),
                "-m",
                str(out),
                "-p",
                "512",
                "-n",
                "128",
                "-r",
                "5",
                "-ngl",
                "99",
                "-o",
                "json",
            ]
            rc = subprocess.run(bench_cmd, stdout=f, stderr=err, env=ENV).returncode
        if rc == 0:
            bench = json.loads((d / "bench.json").read_text(encoding="utf-8", errors="replace"))
            record["speed_vulkan"] = {
                ("pp512" if b["n_prompt"] else "tg128"): {"avg_ts": b["avg_ts"], "stddev_ts": b["stddev_ts"]}
                for b in bench
            }
        else:
            record["speed_vulkan"] = "BENCH_FAILED"
    out.unlink(missing_ok=True)
    (d / "ARM.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(name, record["status"], record.get("bytes"), record.get("kl_primary"), record["projection_types"], flush=True)


def main() -> None:
    assert sha256(IMX) == IMX_SHA
    base = base_hashes()
    only = sys.argv[1:]
    plan = [("noimx" if q in NO_IMATRIX_ONLY else "imx", q) for q in TYPES] + [
        ("noimx", q) for q in TYPES if q in ALSO_NOIMATRIX
    ]
    for series, qtype in plan:
        if not only or f"{series}-{qtype}" in only:
            arm(series, qtype, base)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
