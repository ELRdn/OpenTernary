"""M1 P2: comparison-B full-file PTQ ladder (+ G3 imatrix-source arms) on Vulkan, per PREREGISTRATION.json.

Per arm: llama-quantize -> bytes/sha256/tensor types -> KL scorer (en, ja) -> llama-bench -> delete GGUF
(except KEEP). Resumable: an arm with ARM.json is skipped. Failures are recorded, never retried silently.
"""

import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001")
ROOT = RUN / "p2-ladder"
BIN = Path(r"E:\OpenTernary\tools\llama-c9064dde-vulkan\bin")
SRC = Path(r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\llama.cpp-c9064dded732d81f90b34e6b33d4fbd77cbfa058")
BF16 = Path(r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001\gemma4-e2b-qat-bf16.gguf")
BASE_Q4KM_SHA = "dfb09a6ba8c4d60fb8d088f059200e2ada7f43a22a8b3fdb831482e8974008b7"
SCORER = RUN / "tools" / "score_gguf_kl_vk.exe"
sys.path.insert(0, str(SRC / "gguf-py"))
from gguf import GGUFReader  # noqa: E402

PRE = json.loads((RUN / "PREREGISTRATION.json").read_text(encoding="utf-8"))
TYPES = PRE["arms"]["comparison_b_full_file"]["types"]
NO_IMATRIX_TYPES = {"TQ1_0", "TQ2_0"}
KEEP = {"noimx-Q4_K_M", "imx_all-Q4_K_M", "imx_all-IQ3_M", "imx_all-IQ2_M", "noimx-TQ2_0"}
ENV = {**os.environ, "GGML_VK_VISIBLE_DEVICES": "0", "OT_N_GPU_LAYERS": "99", "PATH": str(BIN) + os.pathsep + os.environ["PATH"]}
IMATRIX_CMD = "-c 512 -b 512 --chunks 800 -ngl 99"


def run(cmd: list[str], log: Path) -> int:
    with log.open("w", encoding="utf-8", errors="replace") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def imatrix(source: str) -> Path:
    out = RUN / "imatrix" / f"{source}.gguf"
    if not out.exists():
        log = RUN / "imatrix" / f"{source}.log"
        cmd = [str(BIN / "llama-imatrix.exe"), "-m", str(BF16), "-f", str(RUN / "imatrix-data" / f"{source}.txt"), "-o", str(out), *IMATRIX_CMD.split()]
        if run(cmd, log) != 0 or not out.exists():
            raise SystemExit(f"imatrix failed: {source}")
    return out


def arm(series: str, qtype: str) -> None:
    name = f"{series}-{qtype}"
    d = ROOT / "arms" / name
    if (d / "ARM.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    out = RUN / "work" / f"{name}.gguf"
    out.parent.mkdir(exist_ok=True)
    record = {"arm": name, "series": series, "type": qtype, "imatrix": None if series == "noimx" else f"imatrix/{series}.gguf"}
    cmd = [str(BIN / "llama-quantize.exe")]
    if series != "noimx":
        cmd += ["--imatrix", str(imatrix(series))]
    cmd += [str(BF16), str(out), qtype, "12"]
    record["quantize_command"] = " ".join(cmd)
    t = time.time()
    rc = run(cmd, d / "quantize.log")
    record["quantize_seconds"] = round(time.time() - t, 1)
    if rc != 0 or not out.exists():
        text = (d / "quantize.log").read_text(encoding="utf-8", errors="replace")
        record["status"] = "REFUSED_REQUIRES_IMATRIX" if "imatrix" in text.lower() and series == "noimx" else "QUANTIZE_FAILED"
        record["log_tail"] = text[-1500:]
        out.unlink(missing_ok=True)
        (d / "ARM.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(name, record["status"], flush=True)
        return
    record["bytes"] = out.stat().st_size
    record["sha256"] = sha256(out)
    if name == "noimx-Q4_K_M":
        record["matches_p1_q4_k_m"] = record["sha256"] == BASE_Q4KM_SHA
    reader = GGUFReader(str(out))
    record["tensor_types"] = dict(collections.Counter(t.tensor_type.name for t in reader.tensors))
    record["tensor_type_bytes"] = dict(sum((collections.Counter({t.tensor_type.name: int(t.n_bytes)}) for t in reader.tensors), collections.Counter()))
    del reader
    record["status"] = "COMPLETE"
    for language in ("en", "ja"):
        ids = RUN / "p1-dev" / f"ids_{language}.txt"
        ref = RUN / "ref-logits" / f"bf16_{language}.otlg"
        with (d / f"{language}.json").open("w") as f, (d / f"{language}.log").open("w") as err:
            rc = subprocess.run([str(SCORER), str(out), str(ids), "--ref", str(ref), str(d / f"{language}.tokens.f32")], stdout=f, stderr=err, env=ENV).returncode
        if rc != 0:
            record["status"] = f"SCORE_FAILED_{language}"
            break
        s = json.loads((d / f"{language}.json").read_text())
        record[language] = {k: s[k] for k in ("scored_tokens", "ppl", "kl_mean", "kl_median", "kl_p99", "kl_max", "top1_agreement")}
    if record["status"] == "COMPLETE":
        record["kl_primary"] = (record["en"]["kl_mean"] + record["ja"]["kl_mean"]) / 2
        with (d / "bench.json").open("w") as f, (d / "bench.log").open("w") as err:
            bench_cmd = [str(BIN / "llama-bench.exe"), "-m", str(out), "-p", "512", "-n", "128", "-r", "5", "-ngl", "99", "-o", "json"]
            rc = subprocess.run(bench_cmd, stdout=f, stderr=err, env=ENV).returncode
        if rc == 0:
            bench = json.loads((d / "bench.json").read_text(encoding="utf-8", errors="replace"))
            record["speed_vulkan"] = {("pp512" if b["n_prompt"] else "tg128"): {"avg_ts": b["avg_ts"], "stddev_ts": b["stddev_ts"]} for b in bench}
        else:
            record["speed_vulkan"] = "BENCH_FAILED"
    if name in KEEP and record["status"] == "COMPLETE":
        keep = RUN / "kept-gguf" / f"{name}.gguf"
        keep.parent.mkdir(exist_ok=True)
        out.replace(keep)
        record["kept"] = str(keep)
    else:
        out.unlink(missing_ok=True)
    (d / "ARM.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(name, record["status"], record.get("bytes"), record.get("kl_primary"), flush=True)


def main() -> None:
    for qtype in TYPES:
        arm("noimx" if qtype in NO_IMATRIX_TYPES else "imx_all", qtype)
    for qtype in TYPES:
        if qtype not in NO_IMATRIX_TYPES:
            arm("noimx", qtype)
    g3 = PRE["arms"]["imatrix_source_comparison_g3"]
    for source in g3["sources"]:
        if source != "imx_all":
            for qtype in g3["types"]:
                arm(source, qtype)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
