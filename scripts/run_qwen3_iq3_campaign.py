"""Finish the prepared campaign within 24 hours, freezing all candidates before final test."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import yaml
from filelock import FileLock

from openternary.research.qwen_acceptance import paired_ppl_upper
from openternary.services.artifacts import file_hash
from openternary.services.process import run_process
from openternary.utils.git import code_provenance

REPO = Path(__file__).resolve().parents[1]


def write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def linux(path: Path) -> str:
    path = path.resolve()
    return "/mnt/" + path.drive[0].lower() + "/" + path.as_posix()[3:]


def fingerprints(paths: list[Path]) -> dict:
    files: list[Path] = []
    for path in paths:
        if not path.exists():
            raise ValueError(f"missing stage input: {path}")
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
        else:
            files.append(path)
    return {str(path.resolve()): file_hash(path) for path in sorted(set(files))}


class Campaign:
    def __init__(self, root: Path, pilot: Path):
        self.root, self.pilot = root.resolve(), pilot.resolve()
        self.cpu, self.gpu = REPO / ".venv/Scripts/python.exe", REPO / ".venv-rocm/Scripts/python.exe"
        self.llama, self.data = self.root / "llama-source-v1", self.root / "data"
        self.config = yaml.safe_load((REPO / "configs/qwen3-iq3-ternary.yaml").read_text())
        preflight = json.loads((self.root / "gpu-preflight.json").read_text())
        self.start = (self.root / "gpu-preflight.json").stat().st_mtime - preflight["seconds"]
        self.deadline = self.start + self.config["cycle_hours"] * 3600
        self.training_deadline = self.deadline - 4 * 3600
        self.stage = "starting"
        self.use_protection = True
        self.method_sha256: str | None = None
        self.dev_passed: dict[str, list[dict]] = {"0.6B": [], "1.7B": []}

    def status(self, stage: str) -> None:
        self.stage = stage
        state = {
            "status": "RUNNING",
            "stage": stage,
            "elapsed_hours": (time.time() - self.start) / 3600,
            "remaining_hours": (self.deadline - time.time()) / 3600,
            "dev_passed": self.dev_passed,
        }
        write(self.root / "campaign-progress.json", state)
        print(json.dumps(state), flush=True)

    def wait(self, path: Path, log: Path | None = None) -> None:
        last = 0.0
        while not path.exists():
            if time.time() >= self.training_deadline:
                raise TimeoutError("training/selection budget exhausted while waiting")
            if log is not None and log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 16000))
                    if b"Traceback (most recent call last)" in stream.read():
                        raise RuntimeError(f"prepared worker failed: {log}")
            if time.time() - last >= 60:
                self.status("waiting for " + path.name)
                last = time.time()
            time.sleep(1)

    def run(
        self, name: str, command: list[str | Path], marker: Path, *, inputs: list[Path], final: bool = False
    ) -> None:
        self.status(name)
        argv = [str(value) for value in command]
        receipt = self.root / ("campaign-" + name + ".json")
        if self.method_sha256 is not None and file_hash(self.root / "method-freeze.json") != self.method_sha256:
            raise ValueError("method changed after the campaign recipe was frozen")
        paths = [*inputs, REPO / "configs/qwen3-iq3-ternary.yaml", REPO / "configs/qwen3-iq3-ternary-execution.yaml"]
        paths += list((self.root / "llama-build/bin").glob("*"))
        paths += [p for p in (self.root / "runtime-manifest.json", self.root / "score-documents") if p.exists()]

        def evidence() -> dict:
            return {
                "command": argv,
                "method_sha256": self.method_sha256,
                "inputs": fingerprints(paths),
                "code": code_provenance(),
                "scripts": {str(p): file_hash(p) for p in (REPO / "scripts").glob("*qwen*.py")},
            }

        key = evidence()
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old["key"] != key or old["output_sha256"] != file_hash(marker):
                raise ValueError(f"completed campaign stage changed: {name}")
            return
        deadline = self.deadline if final else self.training_deadline
        if time.time() >= deadline:
            raise TimeoutError("campaign stage budget exhausted")
        with (self.root / (name + ".campaign.log")).open("a", encoding="utf-8") as log:
            run_process(argv, timeout=deadline - time.time(), stdout=log, cwd=REPO)
        if not marker.is_file():
            raise ValueError(f"stage did not produce its completion marker: {name}")
        if evidence() != key:
            raise ValueError(f"stage inputs/code changed during execution: {name}")
        write(receipt, {"key": key, "output_sha256": file_hash(marker)})

    def evaluate(self, name: str, model: Path, source: Path, *, instructions: bool, final: bool = False) -> Path:
        output = self.root / (("confirm-" if final else "dev-") + name)
        command: list[str | Path] = [
            self.cpu,
            REPO / "scripts/evaluate_qwen3_ternary.py",
            "--model",
            model,
            "--runtime",
            self.root,
            "--tokenizer",
            source,
            "--data",
            self.data,
            "--root",
            output,
        ]
        if final:
            command += ["--split", "test", "--freeze", self.root / "final-freeze.json"]
        if not instructions:
            command += ["--ppl-only"]
        marker = output / ("instructions.json" if instructions else "ppl-ja.json")
        self.run(
            ("confirm-" if final else "eval-") + name + ("-instructions" if instructions else "-ppl"),
            command,
            marker,
            inputs=[
                model,
                source,
                self.data / "data-manifest.json",
                self.data / ("ppl-test.json" if final else "ppl-dev.json"),
                self.data / ("instruction-test.json" if final else "instruction-dev.json"),
            ],
            final=final,
        )
        return output

    def quality(
        self,
        name: str,
        model: str,
        candidate: Path,
        reference_model: Path,
        evaluation: Path,
        baseline: Path,
        diagnostic: Path | None,
        *,
        final: bool = False,
    ) -> Path:
        output = self.root / (name + "-quality.json")
        command: list[str | Path] = [
            self.cpu,
            REPO / "scripts/report_qwen3_ternary.py",
            "--model",
            model,
            "--gguf",
            candidate,
            "--reference-gguf",
            reference_model,
            "--candidate",
            evaluation,
            "--reference",
            baseline,
            "--llama-source",
            self.llama,
            "--output",
            output,
        ]
        if diagnostic is not None:
            command += ["--diagnostic", diagnostic, "--diagnostic-ids", self.pilot / "pilot-ja.ids"]
        if final:
            command += ["--split", "test"]
        inputs = [
            candidate,
            reference_model,
            *evaluation.glob("*.json"),
            *baseline.glob("*.json"),
            evaluation / "instructions.jsonl",
            baseline / "instructions.jsonl",
        ]
        if diagnostic is not None:
            inputs += [diagnostic, diagnostic.with_suffix(".receipt.json"), self.pilot / "pilot-ja.ids"]
        self.run(name + "-quality", command, output, inputs=inputs, final=final)
        return output

    def train_seed(
        self, model: str, seed: int, source: Path, reference: Path, maximum: int, baseline: Path, teacher: Path
    ) -> None:
        label = f"{model}-seed{seed}"
        fit = self.root / (f"fit-rotated-{label}" + ("-v2" if model == "0.6B" and seed == 42 else ""))
        base = self.root / f"shared-Q6-reference-{model}.gguf"
        if seed == 42:
            self.wait(fit / "export-audit.json", self.root / (fit.name + ".log"))
        else:
            self.run(
                "fit-" + label,
                [
                    self.gpu,
                    REPO / "scripts/run_qwen3_iq3_ternary.py",
                    "fit",
                    "--source",
                    source,
                    "--llama-source",
                    self.llama,
                    "--data",
                    self.data,
                    "--root",
                    fit,
                    "--base",
                    base,
                    "--hessians",
                    self.root / f"hessians-{model}.safetensors",
                    "--max-bytes",
                    str(maximum),
                    "--seed",
                    str(seed),
                    "--rotated",
                ],
                fit / "export-audit.json",
                inputs=[source, base, self.root / f"hessians-{model}.safetensors"],
            )
        protected = self.root / ("protected-rotated-" + label)
        if self.use_protection and seed == 42 and model == "0.6B":
            self.wait(protected / "protection-audit.json", self.root / "protect-0.6B-seed42.log")
        elif self.use_protection:
            q6 = self.root / f"Q6_K-{model}.gguf"
            if not q6.exists():
                self.run(
                    "q6-" + model,
                    [
                        "wsl",
                        "-d",
                        "Ubuntu",
                        "--exec",
                        "env",
                        "LD_LIBRARY_PATH=" + linux(self.root / "llama-build/bin"),
                        linux(self.root / "llama-build/bin/llama-quantize"),
                        linux(self.root / f"BF16-{model}.gguf"),
                        linux(q6),
                        "Q6_K",
                        "12",
                    ],
                    q6,
                    inputs=[self.root / f"BF16-{model}.gguf"],
                )
            self.run(
                "protect-" + label,
                [
                    self.gpu,
                    REPO / "scripts/fill_qwen3_protection_budget.py",
                    "--source",
                    source,
                    "--allocation",
                    fit,
                    "--base",
                    base,
                    "--q6",
                    q6,
                    "--hessians",
                    self.root / f"hessians-{model}.safetensors",
                    "--llama-source",
                    self.llama,
                    "--root",
                    protected,
                ],
                protected / "protection-audit.json",
                inputs=[source, fit, base, q6, self.root / f"hessians-{model}.safetensors"],
            )
        allocation, train_base = (protected, protected / "protected-base.gguf") if self.use_protection else (fit, base)
        kind = "protected-" if self.use_protection else "unprotected-"
        ready = self.root / ("qat-preflight-" + kind + label + ".json")
        self.run(
            "qat-preflight-" + label,
            [
                self.gpu,
                REPO / "scripts/preflight_qwen3_qat.py",
                "--source",
                source,
                "--base",
                train_base,
                "--allocation",
                allocation,
                "--sample",
                teacher / "00000.safetensors",
                "--llama-source",
                self.llama,
                "--output",
                ready,
            ],
            ready,
            inputs=[source, train_base, allocation, teacher / "00000.safetensors"],
        )
        resume_root = self.root / ("qat-resume-" + kind + label)
        resume_report = resume_root / "RESULT.json"
        self.run(
            "qat-resume-" + label,
            [
                self.cpu,
                REPO / "scripts/audit_qwen3_qat_resume.py",
                "--source",
                source,
                "--base",
                train_base,
                "--allocation",
                allocation,
                "--teacher",
                teacher,
                "--data",
                self.data,
                "--reference",
                baseline,
                "--reference-model",
                reference,
                "--readiness",
                ready,
                "--llama-source",
                self.llama,
                "--root",
                resume_root,
            ],
            resume_report,
            inputs=[
                source,
                train_base,
                allocation,
                teacher / "manifest.json",
                self.data / "data-manifest.json",
                ready,
                *baseline.glob("*.json"),
                baseline / "instructions.jsonl",
            ],
        )
        trained = self.root / ("qat-" + kind + label)
        self.run(
            "train-" + label,
            [
                self.gpu,
                REPO / "scripts/run_qwen3_iq3_ternary.py",
                "train",
                "--source",
                source,
                "--llama-source",
                self.llama,
                "--data",
                self.data,
                "--root",
                trained,
                "--base",
                train_base,
                "--allocation",
                allocation,
                "--teacher",
                teacher,
                "--reference",
                baseline,
                "--reference-model",
                reference,
                "--readiness",
                ready,
                "--resume-audit",
                resume_report,
                "--seed",
                str(seed),
            ],
            trained / "best-hard.json",
            inputs=[
                source,
                train_base,
                allocation,
                teacher / "manifest.json",
                self.data / "data-manifest.json",
                ready,
                resume_report,
                *baseline.glob("*.json"),
                baseline / "instructions.jsonl",
            ],
        )
        choices = [json.loads(path.read_text()) for path in trained.glob("dev-*.json")]
        choices = sorted(
            (r for r in choices if r["eligible"]),
            key=lambda r: (not r["instruction_screen_pass"], r["worst_ppl_ratio"]),
        )[:3]
        for choice in choices:
            name = label + f"-step{choice['step']}"
            candidate = trained / f"hard-{choice['step']}.gguf"
            evaluation = self.evaluate(name, candidate, source, instructions=False)
            passes = all(
                paired_ppl_upper(
                    json.loads((baseline / f"ppl-{lang}.json").read_text())["documents"],
                    json.loads((evaluation / f"ppl-{lang}.json").read_text())["documents"],
                )["pass"]
                for lang in ("en", "ja")
            )
            if not passes:
                continue
            for language in ("en", "ja"):
                parity = self.root / f"{name}-parity-{language}.json"
                self.run(
                    name + "-parity-" + language,
                    [
                        self.gpu,
                        REPO / "scripts/check_qwen3_deployed_parity.py",
                        "--source",
                        source,
                        "--llama-source",
                        self.llama,
                        "--gguf",
                        candidate,
                        "--ids",
                        evaluation / f"{language}.ids",
                        "--native",
                        evaluation / f"ppl-{language}.json",
                        "--output",
                        parity,
                    ],
                    parity,
                    inputs=[source, candidate, evaluation / f"{language}.ids", evaluation / f"ppl-{language}.json"],
                )
            diagnostic = None
            if model == "0.6B":
                diagnostic = self.root / (name + "-diagnostic.json")
                self.run(
                    name + "-diagnostic",
                    [
                        "wsl",
                        "-d",
                        "Ubuntu",
                        "--exec",
                        "env",
                        "LD_LIBRARY_PATH=" + linux(self.root / "llama-build/bin"),
                        linux(self.root / "score-documents"),
                        linux(candidate),
                        linux(self.pilot / "pilot-ja.ids"),
                        linux(diagnostic),
                        "151936",
                        "12",
                        "512",
                    ],
                    diagnostic,
                    inputs=[candidate, self.pilot / "pilot-ja.ids"],
                )
                write(
                    diagnostic.with_suffix(".receipt.json"),
                    {
                        "model_sha256": file_hash(candidate),
                        "ids_sha256": file_hash(self.pilot / "pilot-ja.ids"),
                        "scorer_sha256": file_hash(self.root / "score-documents"),
                        "output_sha256": file_hash(diagnostic),
                    },
                )
            evaluation = self.evaluate(name, candidate, source, instructions=True)
            report = self.quality(name, model, candidate, reference, evaluation, baseline, diagnostic)
            if json.loads(report.read_text())["status"] == "PASS_DEV":
                self.dev_passed[model].append(
                    {"seed": seed, "model": str(candidate), "diagnostic": str(diagnostic) if diagnostic else None}
                )
                break

    def finish(self) -> None:
        method = self.root / "method-freeze.json"
        self.wait(method)
        recipe = json.loads(method.read_text())
        if not isinstance(recipe["use_protection"], bool):
            raise ValueError("invalid frozen protection policy")
        expected_inputs = {
            "config_sha256": file_hash(REPO / "configs/qwen3-iq3-ternary.yaml"),
            "execution_sha256": file_hash(REPO / "configs/qwen3-iq3-ternary-execution.yaml"),
            "data_manifest_sha256": file_hash(self.data / "data-manifest.json"),
        }
        if any(recipe.get(key) != digest for key, digest in expected_inputs.items()):
            raise ValueError("configuration or data changed after method selection")
        self.use_protection = recipe["use_protection"]
        self.method_sha256 = file_hash(method)
        configurations = {}
        for model in ("0.6B", "1.7B"):
            source = self.pilot / "source" if model == "0.6B" else self.root / "source-1.7B"
            reference = self.pilot / "IQ3_M.gguf" if model == "0.6B" else self.root / "IQ3_M-1.7B.gguf"
            maximum = 314572800 if model == "0.6B" else math.floor(reference.stat().st_size * 0.7808129576316992)
            baseline = self.root / ("eval-IQ3_M-" + model)
            teacher = self.root / ("teacher-0.6B-v2" if model == "0.6B" else "teacher-1.7B")
            self.wait(
                teacher / "manifest.json",
                self.root / ("teacher-0.6B-v2.log" if model == "0.6B" else "teacher-1.7B.log"),
            )
            self.wait(
                baseline / "instructions.json",
                self.root / ("eval-IQ3_M-0.6B-instructions.log" if model == "0.6B" else "eval-IQ3_M-1.7B.log"),
            )
            configurations[model] = (source, reference, maximum, baseline, teacher)
        try:
            for seed in self.config["qat"]["seeds"]:
                for model, values in configurations.items():
                    self.train_seed(model, seed, *values)
        except TimeoutError:
            self.status("training budget exhausted; evaluating frozen eligible candidates")
        if any(len(rows) < 2 for rows in self.dev_passed.values()):
            write(
                self.root / "CAMPAIGN_RESULT.json",
                {
                    "status": "NOT_ACCEPTED_DEV",
                    "dev_passed": self.dev_passed,
                    "final_candidate_evaluations": 0,
                    "reason": "fewer than two dev-passing independent seeds per model",
                },
            )
            return
        frozen_models = [Path(row["model"]) for rows in self.dev_passed.values() for row in rows]
        frozen_models += [values[1] for values in configurations.values()]
        frozen = {
            "model_sha256": [file_hash(path) for path in frozen_models],
            "execution_sha256": file_hash(REPO / "configs/qwen3-iq3-ternary-execution.yaml"),
            "method_sha256": self.method_sha256,
            "dev_passed": self.dev_passed,
            "rule": "all candidates frozen before final test; no retuning",
        }
        freeze_path = self.root / "final-freeze.json"
        if freeze_path.exists():
            if json.loads(freeze_path.read_text()) != frozen:
                raise ValueError("final freeze changed; no reselection after opening final test")
        else:
            write(freeze_path, frozen)
        confirmation = {}
        for model, (source, reference, _maximum, _baseline, _teacher) in configurations.items():
            final_baseline = self.evaluate("IQ3_M-" + model, reference, source, instructions=True, final=True)
            records = []
            for row in self.dev_passed[model]:
                name = f"{model}-seed{row['seed']}-final"
                candidate = Path(row["model"])
                final_eval = self.evaluate(name, candidate, source, instructions=True, final=True)
                report = self.quality(
                    name,
                    model,
                    candidate,
                    reference,
                    final_eval,
                    final_baseline,
                    Path(row["diagnostic"]) if row["diagnostic"] else None,
                    final=True,
                )
                records.append(
                    {"seed": row["seed"], "report": str(report), "status": json.loads(report.read_text())["status"]}
                )
            confirmation[model] = records
        accepted = all(
            sum(r["status"] == "PASS_SINGLE_FINAL_CANDIDATE" for r in rows) >= 2 for rows in confirmation.values()
        )
        write(
            self.root / "CAMPAIGN_RESULT.json",
            {
                "status": "ACCEPTED" if accepted else "NOT_ACCEPTED_FINAL",
                "confirmation": confirmation,
                "elapsed_hours": (time.time() - self.start) / 3600,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    campaign = Campaign(args.root, args.pilot)
    with FileLock(args.root / "campaign.lock", timeout=0):
        try:
            campaign.finish()
        except (TimeoutError, subprocess.CalledProcessError, ValueError, RuntimeError) as error:
            write(
                args.root / "CAMPAIGN_INTERRUPTED.json",
                {
                    "status": "TIME_LIMIT" if isinstance(error, TimeoutError) else "FAILED_STAGE",
                    "stage": campaign.stage,
                    "error": str(error),
                    "elapsed_hours": (time.time() - campaign.start) / 3600,
                },
            )
            raise


if __name__ == "__main__":
    main()
