"""Native CPU article PPL and exact-answer instruction evaluation with owned server cleanup."""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import yaml
from transformers import AutoTokenizer

from openternary.research.qwen_gguf import chat_ids, generation_identity, grade
from openternary.services.artifacts import file_hash
from openternary.services.process import run_process, stop_process_tree


def linux(path: Path) -> str:
    absolute = path.resolve()
    if len(absolute.drive) != 2 or absolute.drive[1] != ":":
        raise ValueError("Windows drive path required")
    return "/mnt/" + absolute.drive[0].lower() + "/" + absolute.as_posix()[3:]


def request(port: int, endpoint: str, data: dict | None = None) -> dict:
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        return cast(dict, json.load(response))


@contextlib.contextmanager
def server(model: Path, runtime: Path, root: Path, threads: int) -> Iterator[int]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    pid_file = root / "server.pid"
    if pid_file.exists():
        raise ValueError("stale owned server PID must be investigated")
    launch = [
        "wsl",
        "-d",
        "Ubuntu",
        "--exec",
        "sh",
        "-c",
        'echo $$ > "$1"; shift; exec "$@"',
        "sh",
        linux(pid_file),
        "env",
        "LD_LIBRARY_PATH=" + linux(runtime / "llama-build/bin"),
        linux(runtime / "llama-build/bin/llama-server"),
        "-m",
        linux(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "-np",
        "1",
        "-ngl",
        "0",
        "-t",
        str(threads),
        "-b",
        "512",
        "-ub",
        "512",
        "--no-warmup",
    ]
    with (root / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            launch, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        try:
            deadline = time.monotonic() + 180
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("owned CPU server failed to start")
                try:
                    request(port, "health")
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.2)
            yield port
        finally:
            if process.poll() is None and pid_file.exists():
                pid = pid_file.read_text().strip()
                if not pid.isdecimal() or int(pid) < 2:
                    raise ValueError("invalid owned Linux PID")
                subprocess.run(
                    ["wsl", "-d", "Ubuntu", "--exec", "/bin/kill", "-TERM", "--", pid],
                    check=True,
                    timeout=15,
                    stdout=log,
                    stderr=log,
                )
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    subprocess.run(
                        ["wsl", "-d", "Ubuntu", "--exec", "/bin/kill", "-KILL", "--", pid],
                        check=True,
                        timeout=15,
                        stdout=log,
                        stderr=log,
                    )
                    stop_process_tree(process)
            if process.poll() is None:
                stop_process_tree(process)
            pid_file.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--freeze", type=Path, help="required candidate/recipe freeze manifest for final test")
    parser.add_argument("--ppl-only", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--execution", type=Path, default=Path("configs/qwen3-iq3-ternary-execution.yaml"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    model_hash = file_hash(args.model)
    if args.split == "test":
        if args.freeze is None:
            raise ValueError("final test requires a frozen candidate/recipe manifest")
        freeze = json.loads(args.freeze.read_text())
        if model_hash not in freeze["model_sha256"] or freeze["execution_sha256"] != file_hash(args.execution):
            raise ValueError("candidate or generation recipe changed after freezing")
    execution = yaml.safe_load(args.execution.read_text())["generation"]
    manifest = json.loads((args.data / "data-manifest.json").read_text())
    for name in (f"ppl-{args.split}.json", f"instruction-{args.split}.json"):
        if file_hash(args.data / name) != manifest["files"][name]:
            raise ValueError("frozen evaluation data changed")
    rows = json.loads((args.data / f"ppl-{args.split}.json").read_text(encoding="utf-8"))
    protocol = {
        "model_sha256": model_hash,
        "execution_sha256": file_hash(args.execution),
        "data_manifest_sha256": file_hash(args.data / "data-manifest.json"),
        "split": args.split,
        "scorer_sha256": file_hash(args.runtime / "score-documents"),
        "generation_sha256": generation_identity(args.tokenizer, args.runtime),
    }
    for language in ("en", "ja"):
        selected = [row for row in rows if row["language"] == language]
        ids_file, output = args.root / f"{language}.ids", args.root / f"ppl-{language}.json"
        receipt = output.with_suffix(".receipt.json")
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old["protocol"] != protocol or old["output_sha256"] != file_hash(output):
                raise ValueError("completed PPL evaluation changed")
            continue
        if output.exists():
            raise ValueError("preserve unreceipted score output; choose fresh evaluation root")
        ids_file.write_text("".join(" ".join(map(str, row["ids"])) + "\n" for row in selected), encoding="ascii")
        command = [
            "wsl",
            "-d",
            "Ubuntu",
            "--exec",
            "env",
            "LD_LIBRARY_PATH=" + linux(args.runtime / "llama-build/bin"),
            linux(args.runtime / "score-documents"),
            linux(args.model),
            linux(ids_file),
            linux(output),
            "151936",
            str(args.threads),
            "512",
        ]
        with (args.root / f"ppl-{language}.log").open("w", encoding="utf-8") as log:
            run_process(command, timeout=7200, stdout=log)
        result = json.loads(output.read_text())
        if result["scored_tokens"] != sum(len(r["ids"]) - 1 for r in selected):
            raise ValueError("PPL target coverage mismatch")
        for row, score in zip(selected, result["documents"], strict=True):
            score.update(id=row["id"], article=row["article"], ids_sha256=row["ids_sha256"])
        result["protocol_evidence"] = protocol
        output.write_text(json.dumps(result, indent=2) + "\n")
        receipt.write_text(json.dumps({"protocol": protocol, "output_sha256": file_hash(output)}, indent=2) + "\n")
        print(json.dumps({"stage": "ppl", "language": language, "ppl": result["ppl"]}), flush=True)
    if args.ppl_only:
        return
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cases = json.loads((args.data / f"instruction-{args.split}.json").read_text(encoding="utf-8"))
    existing = args.root / "instructions.jsonl"
    completed = {}
    if existing.exists():
        for line in existing.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["protocol"] != protocol or record["id"] in completed:
                raise ValueError("instruction resume provenance/uniqueness failed")
            completed[record["id"]] = record
    with server(args.model, args.runtime, args.root, args.threads) as port:
        for mode in ("nonthinking", "thinking"):
            settings = execution[mode]
            for seed in execution["seeds"]:
                for row in cases:
                    identity = f"{row['id']}:{mode}:{seed}"
                    if identity in completed:
                        prior = completed[identity]
                        response = prior["response"]
                        truncated = (
                            bool(response.get("truncated"))
                            or response.get("stop_type") == "limit"
                            or response.get("stopped_limit", False)
                        )
                        grading = grade(
                            response["content"], row["answers"], thinking=mode == "thinking", truncated=truncated
                        )
                        if (
                            prior["document_id"] != row["id"]
                            or prior["mode"] != mode
                            or prior["seed"] != seed
                            or any(prior[key] != value for key, value in grading.items())
                        ):
                            raise ValueError(
                                "completed response identity or grading changed; use fresh evaluation root"
                            )
                        continue
                    prompt = chat_ids(tokenizer, row, thinking=mode == "thinking")
                    response = request(
                        port,
                        "completion",
                        {
                            "prompt": prompt,
                            "n_predict": settings["max_new_tokens"],
                            "temperature": settings["temperature"],
                            "top_p": settings["top_p"],
                            "top_k": settings["top_k"],
                            "min_p": 0,
                            "seed": seed,
                            "cache_prompt": False,
                        },
                    )
                    truncated = (
                        bool(response.get("truncated"))
                        or response.get("stop_type") == "limit"
                        or response.get("stopped_limit", False)
                    )
                    grading = grade(
                        response["content"], row["answers"], thinking=mode == "thinking", truncated=truncated
                    )
                    record = {
                        "id": identity,
                        "document_id": row["id"],
                        "mode": mode,
                        "seed": seed,
                        "protocol": protocol,
                        "response": response,
                        **grading,
                    }
                    with existing.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed[identity] = record
                    print(
                        json.dumps({"stage": "instructions", "done": len(completed), "total": len(cases) * 6}),
                        flush=True,
                    )
    summary = {
        mode: {"records": [r for r in completed.values() if r["mode"] == mode]} for mode in ("nonthinking", "thinking")
    }
    instruction_output = args.root / "instructions.json"
    instruction_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    instruction_output.with_suffix(".receipt.json").write_text(
        json.dumps(
            {
                "protocol": protocol,
                "output_sha256": file_hash(instruction_output),
                "journal_sha256": file_hash(existing),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
