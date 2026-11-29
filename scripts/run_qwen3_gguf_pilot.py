"""Run the CPU pilot with five controls and three mixtures; stop before budgeted search.

Windows controller, pinned llama.cpp CPU tools in Ubuntu WSL. Resume only
verified completed stages in the same run; never overwrite completed results.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from openternary.research.qwen_gguf import (
    check_overrides,
    grade,
    instruction,
    inventory,
    quality_gate,
    select_rows,
    validate_splits,
)
from openternary.services.artifacts import file_hash
from openternary.services.process import run_process, stop_process_tree

REPO = Path(__file__).resolve().parents[1]


def write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def linux(path: Path) -> str:
    absolute = path.resolve()
    if len(absolute.drive) != 2 or absolute.drive[1] != ":":
        raise ValueError("WSL controller requires a Windows drive path")
    return f"/mnt/{absolute.drive[0].lower()}/" + absolute.as_posix()[3:]


class Pilot:
    def __init__(self, root: Path, config: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.config_hash = file_hash(config)
        self.source = Path(self.cfg["llama"]["source"])
        self.build = self.root / "llama-build"
        self.snapshot = self.root / "source"
        self.wsl = ["wsl", "-d", "Ubuntu", "--exec"]
        self.timeout = self.cfg["timeouts"]["command_seconds"]
        self.timings: dict[str, float] = {}
        self.manifest = self.root / "protocol.json"
        if self.manifest.exists():
            if json.loads(self.manifest.read_text(encoding="utf-8"))["config_sha256"] != self.config_hash:
                raise ValueError("run config changed; choose a new run directory")
        else:
            write(
                self.manifest,
                {
                    "status": "PREREGISTERED",
                    "config_sha256": self.config_hash,
                    "config": self.cfg,
                    "search": "NOT_AUTHORIZED_UNTIL_BUDGET_SELECTED",
                    "confirmation_evaluations": 0,
                    "scope": "CPU timing pilot, not quality acceptance",
                },
            )
        (self.root / "logs").mkdir(exist_ok=True)
        os.environ["HF_HOME"] = str(self.root / "hf-cache")
        os.environ["HF_XET_CACHE"] = str(self.root / "hf-cache" / "xet")
        os.environ["HF_HUB_DISABLE_XET"] = "1"

    def step(self, name: str, command: list[str], outputs: list[Path], *, inputs: dict | None = None) -> None:
        receipt = self.root / f"{name}.step.json"
        key = {"command": command, "config_sha256": self.config_hash, "inputs": inputs or {}}
        if receipt.exists():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if previous["key"] != key or any(
                not p.is_file() or previous["outputs"].get(str(p)) != file_hash(p) for p in outputs
            ):
                raise ValueError(f"completed stage changed: {name}")
            self.timings[name] = previous["seconds"]
            return
        for output in outputs:
            if output.exists():
                output.rename(output.with_name(output.name + f".incomplete-{time.time_ns()}"))
        started = time.monotonic()
        print(json.dumps({"stage": name, "status": "RUNNING"}), flush=True)
        with (self.root / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
            run_process(command, timeout=self.timeout, stdout=log)
        elapsed = time.monotonic() - started
        if any(not p.is_file() or not p.stat().st_size for p in outputs):
            raise ValueError(f"stage did not produce outputs: {name}")
        write(receipt, {"key": key, "seconds": elapsed, "outputs": {str(p): file_hash(p) for p in outputs}})
        self.timings[name] = elapsed
        print(json.dumps({"stage": name, "status": "COMPLETE", "seconds": elapsed}), flush=True)

    def tool(self, name: str) -> list[str]:
        return [*self.wsl, "env", f"LD_LIBRARY_PATH={linux(self.build / 'bin')}", linux(self.build / "bin" / name)]

    def prepare(self) -> None:
        from huggingface_hub import snapshot_download
        from validate_cli_gguf import COMMIT, verify_source

        started = time.monotonic()
        verify_source(self.source)
        self.timings["verify_source"] = time.monotonic() - started
        started = time.monotonic()
        snapshot_download(
            self.cfg["model"]["id"],
            revision=self.cfg["model"]["revision"],
            local_dir=self.snapshot,
            cache_dir=self.root / "hf-cache",
            max_workers=4,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
        )
        self.timings["acquisition_or_cache_validation"] = time.monotonic() - started
        source_files = {p.name: file_hash(p) for p in self.snapshot.iterdir() if p.is_file()}
        source_manifest = {"model": self.cfg["model"], "files": source_files, "llama_commit": COMMIT}
        prior = self.root / "source_manifest.json"
        if prior.exists() and json.loads(prior.read_text(encoding="utf-8")) != source_manifest:
            raise ValueError("frozen source files changed")
        write(prior, source_manifest)
        build_tools = self.source.parent.parent / "envs" / "wsl-cpu" / "bin"
        cmake = linux(build_tools / "cmake")
        self.step(
            "configure",
            [
                *self.wsl,
                cmake,
                "-S",
                linux(self.source),
                "-B",
                linux(self.build),
                "-G",
                "Ninja",
                "-DCMAKE_MAKE_PROGRAM=" + linux(build_tools / "ninja"),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_CUDA=OFF",
                "-DGGML_VULKAN=OFF",
                "-DLLAMA_CURL=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
            ],
            [self.build / "CMakeCache.txt"],
        )
        self.step(
            "build",
            [
                *self.wsl,
                cmake,
                "--build",
                linux(self.build),
                "-j",
                "8",
                "--target",
                "llama-quantize",
                "llama-imatrix",
                "llama-server",
            ],
            [self.build / "bin" / name for name in ("llama-quantize", "llama-imatrix", "llama-server")],
        )
        scorer = REPO / "scripts" / "score_gguf_documents.cpp"
        self.step(
            "build_scorer",
            [
                *self.wsl,
                "c++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                linux(self.source / "include"),
                "-I",
                linux(self.source / "ggml" / "include"),
                linux(scorer),
                "-L",
                linux(self.build / "bin"),
                "-Wl,-rpath," + linux(self.build / "bin"),
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-o",
                linux(self.build / "bin" / "score-documents"),
            ],
            [self.build / "bin" / "score-documents"],
            inputs={"cpp_sha256": file_hash(scorer)},
        )
        self.step(
            "convert",
            [
                self.cfg["llama"]["converter_python"],
                str(self.source / "convert_hf_to_gguf.py"),
                str(self.snapshot),
                "--outfile",
                str(self.root / "BF16.gguf"),
                "--outtype",
                "bf16",
            ],
            [self.root / "BF16.gguf"],
            inputs=source_files,
        )
        self.freeze_data()

    def freeze_data(self) -> None:
        from huggingface_hub import HfApi, hf_hub_download
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.snapshot, local_files_only=True, trust_remote_code=False)
        self.vocab_size = json.loads((self.snapshot / "config.json").read_text())["vocab_size"]
        marker = self.root / "data_manifest.json"
        if marker.exists():
            info = json.loads(marker.read_text(encoding="utf-8"))
            for filename, expected in info["files"].items():
                if file_hash(self.root / filename) != expected:
                    raise ValueError("frozen dataset changed")
            self.timings["freeze_data"] = info["seconds"]
            return
        import pyarrow.parquet as pq

        started = time.monotonic()
        api = HfApi()
        dataset_sources = [
            ("en", "rajpurkar/squad", self.cfg["data"]["squad_revision"], "plain_text/validation"),
            ("ja", "shunk031/JGLUE", self.cfg["data"]["jglue_revision"], "JSQuAD/jglue-validation"),
        ]
        splits: dict[str, list] = {"calibration": [], "validation": [], "test": []}
        provenance = []
        for language, repo, revision, prefix in dataset_sources:
            files = sorted(
                p
                for p in api.list_repo_files(repo, repo_type="dataset", revision=revision)
                if p.startswith(prefix) and p.endswith(".parquet")
            )
            if not files:
                raise ValueError(f"no pinned parquet files: {repo}/{prefix}")
            rows = []
            for filename in files:
                path = Path(
                    hf_hub_download(
                        repo, filename, repo_type="dataset", revision=revision, cache_dir=self.root / "hf-cache"
                    )
                )
                rows.extend(pq.read_table(path).to_pylist())
                provenance.append({"repo": repo, "revision": revision, "file": filename, "sha256": file_hash(path)})
            chosen = select_rows(rows, self.tokenizer, language, self.cfg["data"])
            for split in splits:
                splits[split].extend(chosen[split])
        validate_splits(splits)
        files = []
        for split, rows in splits.items():
            path = self.root / f"{split}.json"
            write(path, rows)
            files.append(path)
        calibration = self.root / "calibration.txt"
        calibration.write_text("\n\n".join(row["text"] for row in splits["calibration"]), encoding="utf-8")
        files.append(calibration)
        self.timings["freeze_data"] = time.monotonic() - started
        write(
            marker,
            {
                "files": {p.name: file_hash(p) for p in files},
                "sources": provenance,
                "seconds": self.timings["freeze_data"],
                "split": "article hash modulo 6",
                "tokenizer_sha256": file_hash(self.snapshot / "tokenizer.json"),
                "special_tokens": "HF tokenizer add_special_tokens=True; no forced BOS",
                "vocab_size": self.vocab_size,
                "confirmation_evaluations": 0,
            },
        )

    def quantize(self) -> dict[str, dict]:
        import gguf

        imatrix = self.root / "imatrix.gguf"
        self.step(
            "imatrix",
            [
                *self.tool("llama-imatrix"),
                "-m",
                linux(self.root / "BF16.gguf"),
                "-f",
                linux(self.root / "calibration.txt"),
                "-o",
                linux(imatrix),
                "-c",
                "512",
                "-b",
                "512",
                "-t",
                str(self.cfg["llama"]["threads"]),
                "-ngl",
                "0",
            ],
            [imatrix],
            inputs={
                "calibration": file_hash(self.root / "calibration.txt"),
                "source": file_hash(self.root / "BF16.gguf"),
            },
        )
        variants: dict[str, dict] = {"BF16": {}}
        for kind in ("IQ1_M", "IQ2_M", "TQ1_0", "IQ3_M"):
            variants[kind] = {}
        for layer in self.cfg["pilot"]["layers"]:
            variants[f"IQ1_M-TQ-up{layer}"] = {f"blk.{layer}.ffn_up.weight": "TQ1_0"}
        inventories: dict[str, dict] = {}
        for name, overrides in variants.items():
            output = self.root / f"{name}.gguf"
            if name != "BF16":
                command = [*self.tool("llama-quantize"), "--imatrix", linux(imatrix)]
                for tensor, dtype in overrides.items():
                    command += ["--tensor-type", f"^{tensor.replace('.', '[.]')}$={dtype.lower()}"]
                command += [
                    linux(self.root / "BF16.gguf"),
                    linux(output),
                    "IQ1_M" if overrides else name,
                    str(self.cfg["llama"]["threads"]),
                ]
                self.step("quantize-" + name, command, [output], inputs={"imatrix": file_hash(imatrix)})
            result = inventory(gguf.GGUFReader(output), output.stat().st_size)
            result["sha256"] = file_hash(output)
            if overrides:
                check_overrides(inventories["IQ1_M"], result, overrides)
            inventories[name] = result
        write(self.root / "tensor_inventory.json", inventories)
        return inventories

    def request(self, port: int, endpoint: str, data: dict | None = None) -> dict:
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/{endpoint}", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.cfg["timeouts"]["request_seconds"]) as response:
            return json.load(response)

    @contextlib.contextmanager
    def server(self, name: str, *, label: str):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        pid_file = self.root / f"server-{label}.pid"
        if pid_file.exists():
            raise ValueError("stale server PID; verify previous owned server before restarting")
        launch = [
            *self.wsl,
            "sh",
            "-c",
            'echo $$ > "$1"; shift; exec "$@"',
            "sh",
            linux(pid_file),
            "env",
            f"LD_LIBRARY_PATH={linux(self.build / 'bin')}",
            linux(self.build / "bin" / "llama-server"),
            "-m",
            linux(self.root / f"{name}.gguf"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "2048",
            "-np",
            "1",
            "-ngl",
            "0",
            "-t",
            str(self.cfg["llama"]["threads"]),
            "-b",
            "512",
            "-ub",
            "512",
            "--no-warmup",
        ]
        with (self.root / "logs" / f"server-{label}.log").open("w", encoding="utf-8") as log:
            started = time.monotonic()
            process = subprocess.Popen(
                launch, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            try:
                deadline = started + 180
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("owned llama-server failed to start")
                    try:
                        self.request(port, "health")
                        break
                    except (urllib.error.URLError, TimeoutError):
                        time.sleep(0.2)
                self.timings[f"load-{label}"] = time.monotonic() - started
                yield port
            finally:
                if pid_file.exists() and process.poll() is None:
                    pid = pid_file.read_text().strip()
                    if not pid.isdecimal() or int(pid) < 2:
                        raise ValueError("invalid owned Linux PID")
                    subprocess.run(
                        [*self.wsl, "/bin/kill", "-TERM", "--", pid],
                        check=True,
                        timeout=15,
                        stdout=log,
                        stderr=log,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        subprocess.run(
                            [*self.wsl, "/bin/kill", "-KILL", "--", pid],
                            check=True,
                            timeout=15,
                            stdout=log,
                            stderr=log,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        stop_process_tree(process)
                if process.poll() is None:
                    stop_process_tree(process)
                pid_file.unlink(missing_ok=True)

    def evaluate(self, name: str, inventories: dict, *, replay: bool = False) -> dict:
        tag = "replay-" + name if replay else name
        rows = json.loads((self.root / "validation.json").read_text(encoding="utf-8"))
        chosen = [row for language in ("en", "ja") for row in rows if row["language"] == language]
        result = {
            "model": name,
            "file_bytes": inventories[name]["file_bytes"],
            "ppl": {},
            "scope": "PILOT_ONLY_NOT_QUALITY_ACCEPTANCE",
            "confirmation_evaluations": 0,
        }
        for language in ("en", "ja"):
            documents = [row for row in chosen if row["language"] == language][
                : self.cfg["pilot"]["documents_per_language"]
            ]
            ids = self.root / f"pilot-{language}.ids"
            ids.write_text("".join(" ".join(map(str, row["ids"])) + "\n" for row in documents), encoding="ascii")
            output = self.root / f"ppl-{tag}-{language}.json"
            self.step(
                f"ppl-{tag}-{language}",
                [
                    *self.tool("score-documents"),
                    linux(self.root / f"{name}.gguf"),
                    linux(ids),
                    linux(output),
                    str(self.vocab_size),
                    str(self.cfg["llama"]["threads"]),
                    str(self.cfg["data"]["max_document_tokens"]),
                ],
                [output],
                inputs={"ids": file_hash(ids), "model": inventories[name]["sha256"]},
            )
            score = json.loads(output.read_text())
            if score["scored_tokens"] != sum(len(row["ids"]) - 1 for row in documents) or score[
                "document_count"
            ] != len(documents):
                raise ValueError("PPL target coverage mismatch")
            result["ppl"][language] = score["ppl"]
        response_path = self.root / f"generation-{tag}.json"
        if response_path.exists():
            responses = json.loads(response_path.read_text(encoding="utf-8"))
            if responses["model_sha256"] != inventories[name]["sha256"]:
                raise ValueError("generation model mismatch")
            self.timings.update(responses["timings"])
            result.update(responses["modes"])
        else:
            modes = {}
            cases = [
                row
                for language in ("en", "ja")
                for row in [r for r in rows if r["language"] == language][
                    : self.cfg["pilot"]["instructions_per_language"]
                ]
            ]
            with self.server(name, label=tag) as port:
                for mode in ("nonthinking", "thinking"):
                    records = []
                    started = time.monotonic()
                    for row in cases:
                        prompt = self.tokenizer.apply_chat_template(
                            [{"role": "user", "content": instruction(row)}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=mode == "thinking",
                        )
                        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                        runtime_ids = self.request(
                            port, "tokenize", {"content": prompt, "add_special": False, "parse_special": True}
                        )["tokens"]
                        if runtime_ids != prompt_ids:
                            raise ValueError("HF/GGUF prompt tokenization mismatch")
                        raw_ids = self.request(port, "tokenize", {"content": row["text"], "add_special": True})[
                            "tokens"
                        ]
                        if raw_ids != row["ids"]:
                            raise ValueError("HF/GGUF document tokenization mismatch")
                        settings = self.cfg["generation"][mode]
                        output = self.request(
                            port,
                            "completion",
                            {
                                "prompt": prompt_ids,
                                **settings,
                                "seed": self.cfg["pilot"]["seed"],
                                "cache_prompt": False,
                                "stream": False,
                            },
                        )
                        truncated = bool(output.get("stop_type") == "limit" or output.get("truncated"))
                        if (
                            output.get("tokens_predicted", 0) >= settings["n_predict"]
                            and output.get("stop_type") != "eos"
                        ):
                            truncated = True
                        records.append(
                            {
                                "id": row["id"],
                                "language": row["language"],
                                "seed": self.cfg["pilot"]["seed"],
                                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                "raw": output,
                                "grade": grade(
                                    output["content"], row["answers"], thinking=mode == "thinking", truncated=truncated
                                ),
                            }
                        )
                        print(
                            json.dumps(
                                {
                                    "model": name,
                                    "mode": mode,
                                    "case": row["id"],
                                    **{key: records[-1]["grade"][key] for key in ("correct", "truncated", "collapse")},
                                }
                            ),
                            flush=True,
                        )
                    self.timings[f"generate-{tag}-{mode}"] = time.monotonic() - started
                    count = len(records)
                    modes[mode] = {
                        "accuracy": sum(r["grade"]["correct"] for r in records) / count,
                        "collapse": sum(r["grade"]["collapse"] for r in records),
                        "truncation_rate": sum(r["grade"]["truncated"] for r in records) / count,
                        "records": records,
                    }
            timing_subset = {
                k: v for k, v in self.timings.items() if k == f"load-{tag}" or k.startswith(f"generate-{tag}-")
            }
            write(
                response_path, {"model_sha256": inventories[name]["sha256"], "modes": modes, "timings": timing_subset}
            )
            result.update(modes)
        write(self.root / f"result-{tag}.json", result)
        return result

    def report(self, results: dict) -> None:
        import statistics

        quant_seconds = statistics.median(v for k, v in self.timings.items() if k.startswith("quantize-"))
        ppl_seconds = statistics.median(self.timings[f"ppl-{name}-{lang}"] for name in results for lang in ("en", "ja"))
        # shortcut: linear scaling includes repeated loads; replace with full-dev timings after choosing a budget.
        full_dev_seconds = quant_seconds + 16 * ppl_seconds
        report = {
            "status": "PILOT_COMPLETE_BUDGET_REQUIRED",
            "confirmation_evaluations": 0,
            "quality_accepted": False,
            "baseline_completion_valid": {
                name: {
                    mode: 1 - results[name][mode]["truncation_rate"] >= self.cfg["gate"]["baseline_completion_min"]
                    for mode in ("nonthinking", "thinking")
                }
                for name in ("BF16", "IQ1_M", "IQ2_M", "TQ1_0", "IQ3_M")
            },
            "pilot_only_gate_diagnostics": {
                name: quality_gate(results["IQ1_M"], row, self.cfg["gate"])
                for name, row in results.items()
                if name.startswith("IQ1_M-TQ-")
            },
            "scorer_parity": json.loads((self.root / "hf-scorer-parity.json").read_text()),
            "replay": json.loads((self.root / "REPLAY_AUDIT.json").read_text()),
            "results": results,
            "timings_seconds": self.timings,
            "search_estimate": {
                "max_single_tensor_trials": 392,
                "full_dev_seconds_per_trial": full_dev_seconds,
                "full_single_tensor_hours": 392 * full_dev_seconds / 3600,
                "scope": "linear estimate; excludes combination, generation and confirmation",
                "candidate_counts": {str(n): n * full_dev_seconds / 3600 for n in (21, 98, 392)},
            },
        }
        write(self.root / "RESULT.json", report)
        failure = self.root / "FAILURE.json"
        if failure.exists():
            failure.rename(self.root / "logs" / f"resolved-failure-{time.time_ns()}.json")
        lines = [
            "# Qwen3-0.6B GGUF timing pilot",
            "",
            "Status: PILOT_COMPLETE_BUDGET_REQUIRED. Quality is not accepted.",
            "Confirmation evaluations: 0. Both thinking modes measured separately.",
            "",
            "| Model | MiB | EN PPL | JA PPL | Nonthinking correct | Thinking correct |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, row in results.items():
            lines.append(
                f"| {name} | {row['file_bytes'] / 2**20:.2f} | {row['ppl']['en']:.4f} | {row['ppl']['ja']:.4f} | "
                f"{row['nonthinking']['accuracy']:.0%} | {row['thinking']['accuracy']:.0%} |"
            )
        lines += [
            "",
            f"Estimated full-dev single-tensor trial: {full_dev_seconds:.1f} seconds.",
            f"Estimated 392-trial screen: {392 * full_dev_seconds / 3600:.2f} hours, excluding later stages.",
            "",
            "No budgeted search, confirmation evaluation, QAT or custom format was run.",
            "Four documents and four instructions per mode are timing samples, not quality evidence.",
        ]
        (self.root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write(
            self.root / "code_manifest.json",
            {
                str(path.relative_to(REPO)): file_hash(path)
                for path in (
                    Path(__file__),
                    REPO / "src/openternary/research/qwen_gguf.py",
                    REPO / "scripts/score_gguf_documents.cpp",
                    REPO / "scripts/check_qwen3_bf16_parity.py",
                )
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/qwen3-06b-gguf-pilot.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Use the pinned source's reader rather than a separately installed gguf version.
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(cfg["llama"]["source"]) / "gguf-py"))
    pilot = Pilot(args.output, args.config)
    try:
        pilot.prepare()
        inventories = pilot.quantize()
        results = {}
        for name in inventories:
            results[name] = pilot.evaluate(name, inventories)
            if name == "BF16":
                probe = REPO / "scripts/check_qwen3_bf16_parity.py"
                pilot.step(
                    "hf-scorer-parity",
                    [
                        sys.executable,
                        str(probe),
                        "--root",
                        str(pilot.root),
                        "--output",
                        str(pilot.root / "hf-scorer-parity.json"),
                    ],
                    [pilot.root / "hf-scorer-parity.json"],
                    inputs={
                        "probe": file_hash(probe),
                        "ids_en": file_hash(pilot.root / "pilot-en.ids"),
                        "ids_ja": file_hash(pilot.root / "pilot-ja.ids"),
                    },
                )
        candidates = [
            name
            for name in results
            if name.startswith("IQ1_M-TQ-") and results[name]["file_bytes"] <= results["IQ1_M"]["file_bytes"]
        ]
        best = min(candidates, key=lambda name: sum(math.log(value) for value in results[name]["ppl"].values()))
        repeated = pilot.evaluate(best, inventories, replay=True)
        matches = repeated["ppl"] == results[best]["ppl"]
        for mode in ("nonthinking", "thinking"):

            def observable(row):
                return row["grade"], row["raw"]["content"], row["raw"]["tokens_predicted"]

            matches = matches and (
                [observable(row) for row in repeated[mode]["records"]]
                == [observable(row) for row in results[best][mode]["records"]]
            )
        write(
            pilot.root / "REPLAY_AUDIT.json",
            {
                "candidate": best,
                "exact_observables_match": matches,
                "scope": "fresh CPU processes, same pilot dev IDs and seed",
            },
        )
        if not matches:
            raise ValueError("pilot repeat did not reproduce PPL and generation observables")
        pilot.report(results)
    except BaseException as error:
        write(
            pilot.root / "FAILURE.json",
            {
                "status": "FAILED_NOT_ACCEPTED",
                "error": str(error),
                "type": type(error).__name__,
                "timings_seconds": pilot.timings,
            },
        )
        raise


if __name__ == "__main__":
    main()
