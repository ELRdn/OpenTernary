# Qwen3-0.6B: ternary mixed-GGUF pilot

The current milestone is a timing pilot, before a separately budgeted search.
It uses `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`,
not Qwen3-0.6B-Base. Gemma experiments and their acceptance status are unchanged.

Run from the repository root on Windows, with Ubuntu WSL available:

```powershell
& .venv-rocm/Scripts/python.exe -u scripts/run_qwen3_gguf_pilot.py `
  --output E:/OpenTernary/runs/qwen3-06b-gguf-pilot-20261020-001
```

The fixed environment paths and experiment parameters are in
`configs/qwen3-06b-gguf-pilot.yaml`. No dependencies are installed by the runner.
The configured llama.cpp source is verified against the existing pinned archive;
the existing adjacent WSL CPU environment supplies CMake/Ninja. All new build
outputs, model files, dataset caches and logs stay inside the new run directory.
Resume checks the config, frozen source, dataset and completed-stage output hashes.
An interrupted stage's partial output is retained with an `incomplete` suffix.

## Comparisons

Five controls: BF16, IQ1_M, IQ2_M, TQ1_0 and IQ3_M. Every low-bit control is quantized
directly from the same BF16 GGUF, with the same calibration imatrix. Three mixed
candidates start with the IQ1_M preset and override only `ffn_up.weight` at
layers 0, 14 or 27 to TQ1_0. Actual output types are checked, including fallback.
The public `UD-IQ1_M` and `UD-IQ3_XXS` are separate external methods; this pilot
does not claim to reproduce or outperform Unsloth's recipe.

The pinned SQuAD/JSQuAD validation sources supply separate article partitions:
English/Japanese each have 64 calibration, 16 dev and 16 confirmation documents.
Normalized text hashes and source IDs must be unique; article titles may not
cross splits. Entire selected documents must fit in 512 tokenizer tokens.
Calibration uses only calibration documents. Confirmation is frozen but never
evaluated during the pilot. Source licenses remain SQuAD CC-BY-SA-4.0 and JGLUE
CC-BY-4.0; source revisions and parquet hashes are saved with the data.

PPL uses native tokenizer special-token behavior and identical frozen IDs. Every
document starts with a cleared KV cache; positions 1 through N-1 are scored, with
no artificial Gemma BOS, padding, truncation or document concatenation. The C++
scorer is based on the existing whole-document NLL approach, with Qwen vocabulary
validation and no hardcoded Gemma token assumptions.

Generation uses the same extractive QA instructions and frozen exact-answer
grading for both modes. Thinking is explicitly selected in the official chat
template. Sampling settings follow Qwen's model card; output limits are 256 for
nonthinking and 1,024 for thinking. The pilot uses seed 42 and two instructions
per language per mode; a later full comparison uses seeds 42/43/44. Raw responses,
token counts, server timings, missing thinking terminators, truncations, empty
answers and repetitions are saved. HF/GGUF tokenization must agree.

## Decision boundary

`RESULT.json`, `tensor_inventory.json` and `REPORT.md` contain measurements and
the projected cost of a 392-trial single-tensor screen. The estimate scales the
two-document-per-language pilot to 16 documents per language; it excludes later
combination trials, generation and confirmation. It is an estimate, not a runtime
guarantee. The runner has no automatic search phase and always reports
`PILOT_COMPLETE_BUDGET_REQUIRED`, with quality acceptance false.

After choosing a search budget, the agreed next recipe screens the 196 projection
tensors with TQ1_0 and IQ2_XXS overrides, retaining the IQ1_M assignment elsewhere.
Evaluate larger tensors first, then names; reevaluate combinations on full dev
before fixing one candidate for confirmation. Embeddings, output and norms keep
the baseline assignment. Success requires actual file size at most IQ1_M,
at least 1% better PPL in each language, at most two percentage points of
instruction regression in each mode, zero collapse and no worse truncation.
A baseline completion rate below 80% invalidates that generation comparison.

The pilot is not evidence of a new quantization algorithm, final quality,
GPU/mobile speed or generalization beyond this model. No QAT or new GGUF type is
included. No Git commit or push is performed.

## 2026-10-20 measurements

The seven-model pilot ran on a Ryzen 9 7900X, Ubuntu WSL CPU backend with 12
threads. The [run report](../../runs/qwen3-06b-gguf-pilot-20261020-001/REPORT.md)
contains raw-result links and the machine-readable `RESULT.json` alongside it.
Each PPL value below covers only two independent documents in that language;
each generation percentage covers four prompts with seed 42.

| Model | File MiB | English PPL | Japanese PPL | Nonthinking / thinking exact answer |
|---|---:|---:|---:|---:|
| BF16 | 1439.43 | 33.52 | 27.82 | 2/4 / 4/4 |
| IQ1_M | 254.73 | 3195.57 | 10548.46 | 0/4 / 0/4 |
| IQ2_M (follow-up) | 316.39 | 91.14 | 99.95 | 0/4 / 0/4 |
| TQ1_0 | 299.69 | 25925971.67 | 10720716.08 | 0/4 / 0/4 |
| IQ3_M | 384.21 | 39.54 | 38.64 | 0/4 / 2/4 |
| IQ1_M + layer-14 up TQ1_0 | 254.71 | 3213.12 | 9071.52 | 0/4 / 0/4 |

All three mixtures save exactly 24 KiB relative to the self-built IQ1_M.
Layer 14 has the best geometric-mean pilot PPL among the three, but worsens
English PPL and does not repair instruction generation. No candidate meets the
agreed conditions. IQ1_M's 100% generation truncation also makes it an invalid
baseline for the planned instruction non-regression comparison at these settings.
These are negative pilot observations, not general benchmark scores.

Tool build took about 100 seconds after 43 seconds of configuration; BF16
conversion took 34.6 seconds, imatrix collection 44.7 seconds, and each low-bit
quantization 14.1–26.5 seconds. Linear extrapolation estimates roughly 25.4 minutes
for 21 single-tensor full-dev PPL trials, 1.98 hours for 98, and 7.91 hours for 392.
These estimates exclude generation, combinations and confirmation, and include
repeated model-loading overhead. A new search still requires a chosen budget.

Verification passed: nine new unit tests and two related existing tests, scoped
Ruff/format checks, mypy for the new research module, and a warning-clean C++
build. Independent CPU HF BF16 scoring on the same four documents differs by at
most 0.01018 mean NLL per token from GGUF, below the preregistered 0.02 numerical
cross-check tolerance. This is not a claim of exact HF/GGUF equivalence.
Layer-14's PPL, all eight response texts, predicted-token counts and grades match
in fresh CPU processes. All 310 unmodified tensor payloads are byte-identical to
the IQ1_M control for each mixture. Confirmation evaluations remain zero.

### IQ2_M follow-up, same protocol

At the user's request, an IQ2_M control was added from the same BF16 GGUF and
imatrix, with the same dev token IDs, prompts, seed 42, sampling settings and CPU
backend. The original seven-model aggregate files are retained with a
`.before-IQ2_M` suffix; their per-model measurements are reused unchanged.

IQ2_M is 316.39 MiB, 17.65% smaller than IQ3_M. Its EN/JA PPL is 91.1429/99.9513,
substantially below IQ1_M but above IQ3_M on these two documents per language.
Exact answers are 0/4 in both modes. Nonthinking truncates on 3/4 cases, with
repetition detected on those three; thinking reaches the 1,024-token limit on
all four, without completing the thinking block. Both modes fail the 80%
baseline-completion requirement, so this is not a usable instruction baseline
under the fixed pilot settings. IQ2_M quantization took 33.985 seconds.

The runner now includes five controls and three mixtures. The follow-up passes
the nine scoped tests, Ruff/format checks and matched-input artifact checks.
Neither the confirmation set nor the budgeted search was evaluated.
