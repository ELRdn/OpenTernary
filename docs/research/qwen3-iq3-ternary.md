# Qwen3 IQ3-baseline ternary campaign

Implementation, native correctness, PTQ, QAT, independent quality and repeated
training seeds are separate gates. Launching a stage is not completion.

Agent entry point: [Claude / other-agent handoff (Japanese)](qwen3-iq3-ternary-handoff.ja.md)
lists final artifacts, frozen constraints, runtime pitfalls and the authorization
needed for any new experiment. The old campaign is closed; do not restart it.

**Final outcome (2026-10-22 03:58 JST):** The original training/selection
deadline ended the campaign with `NOT_ACCEPTED_DEV`; the 03:58:42 process
check found no remaining experiment workers. The preselected 0.6B seed42
step750 file meets the old diagnostic target: 314,213,152 bytes (299.657 MiB),
JA PPL 28.649033357081, exactly reproduced in a fresh native process. That
diagnostic has only two documents/226 scored tokens. All three evaluated
0.6B candidates fail the independent IQ3_M dev gate. The 1.7B run reached
100 soft-ramp updates with a committed, hash-verified checkpoint; it did
not reach the 450-update eligibility floor. Seeds43/44, trained transfer,
full quality acceptance and final test remain uncompleted/unverified.
Final-candidate test evaluations: zero. No deadline or acceptance rule was
relaxed. See `E:/OpenTernary/runs/qwen3-iq3-ternary-001/FINAL_REPORT.ja.md`,
`FINAL_RESULT.json`, `final-runtime-state.json` and the original
`CAMPAIGN_RESULT.json`. Historical running-stage descriptions below remain
as a record; `campaign-progress.json` can retain its last RUNNING stage
after the controller has exited.

## Accepted objective and evidence

- BF16 initialization and BF16 teacher; actual encoded IQ3_M values for protected
  weights. IQ1_M is historical only. At least 50% of Attention/MLP projection
  parameters must use one symmetric `scale × {-1,0,+1}` plane.
- 0.6B: standalone file ≤314,572,800 bytes; old diagnostic Japanese PPL ≤38.64
  without rounding. Independent EN/JA article-bootstrap one-sided 95% upper PPL
  ratio ≤1.02 against original IQ3_M.
- 1.7B: same frozen algorithm/hyperparameters, own calibration and IQ3_M baseline;
  size ratio ≤0.7808129576316992, same independent relative quality gate.
- Both thinking modes; instruction accuracy loss ≤2 points, zero collapse,
  truncation no worse than IQ3_M, baseline completion ≥80%.
- Seeds 42/43/44; at least two successful independent training initializations
  per model; ≥200 hard-only updates after the 250-update ramp.
- A 24-hour cycle limits resources; it does not guarantee acceptance.

Settings: `configs/qwen3-iq3-ternary.yaml` and
`configs/qwen3-iq3-ternary-execution.yaml`. Data manifests hash the frozen protocol.

## Expert checks that change the task

| Work | Primary material | Independent decision rule |
| --- | --- | --- |
| Audit real storage, including tied weights | GGUF byte streams and original safetensors | Entire file bytes, payload hashes, parameter coverage |
| Prove rotation before attributing quality to it | Actual stored signs and native graph | FP64 identity and quantization-disabled full-model NLL |
| Optimize propagated activation error | Train-only BF16 Gram matrices | GPTQ inverse-Cholesky compensation, then hard dev NLL/instruction scores |
| Separate fitting, selection and confirmation | Pinned train datasets and whole Wikipedia articles | Article/text/near-duplicate separation, frozen IDs, paired bootstrap, unopened test |
| Check deployment arithmetic | Pinned llama.cpp and hard snapshots | Exhaustive codec tests, Python/native mean NLL difference ≤0.001, GGUF-alone loading |
| Test scale transfer | Same recipe on 1.7B | Own IQ3_M comparison and independently initialized successful seeds |

Rotation/compensation/QAT benefits are hypotheses until whole-model quality
passes. Local reconstruction loss is not evidence of retained capability.
Shared Q6_K/Q4_K controls isolate savings due to embedding/head storage sharing.

## Codec and native implementation

Private type `OT_TQ1_G128` (43 in this pinned fork only) retains the TQ1_0 52-byte
trit order and adds two FP16 scales: 56 bytes/256 weights = 1.75 bpw. No offset or
residual plane. Export uses GPU-selected hard codes directly.

Row convention: `x′=xR`, `W′=WR`, `R=D H128/sqrt(128)`. GGUF metadata contains
actual signs as hexadecimal nibbles, least significant bit first; no portable
PRNG assumption or external sidecar is needed.

`prepare_qwen3_ternary_runtime.py` verifies the fixed source and creates an
isolated fork with `runtime.patch` and per-file before/after hashes. Changes
reach the real modular converter (`conversion/qwen.py`), tensor allocation,
block structure, codec, C/Python types, CPU dispatch and Qwen graph. `--update`
refuses to overwrite an externally modified generated fork.

The explicit GGUF key `openternary.reference_f32="v1"` selects FP32 decoded linear
matmul and FP32 KV, disabling flash attention and CPU repacking. Stored low-bit
payloads are preserved. Memory/time costs are unoptimized; no speedup is claimed.
Ordinary IQ3_M default execution remains unchanged and is a separate comparator.

This reference path is necessary for the strict numerical gate: ordinary Q8_K
activation emulation differed by >0.001 whole-model NLL; FP32 KV alone did not
repair it. Floating reduction differences can cross activation rounding boundaries.
The arithmetic change has its own control and is reported explicitly.

## Fresh results: `qwen3-iq3-ternary-001`

Artifacts: `E:/OpenTernary/runs/qwen3-iq3-ternary-001`.

| Check | Actual result | Limit |
| --- | --- | --- |
| RX 9070 XT, sequence 512, genuine full Qwen loss, CPU AdamW save/resume | Exact replay; GPU peak 2,317,379,584 bytes | One trainable projection, not whole-model QAT proof |
| 243 five-trit words, Python versus native | All 62,208 decoded floats exactly equal; CPU dot passes | Codec correctness only |
| Original IQ3_M native replay | Full diagnostic JSON exactly reproduced; JA PPL 38.644169022446 | Rounded 38.64 does not meet ≤38.64 |
| Shared Q6 | 336,026,720 bytes; diagnostic JA PPL 37.348055219491 | Above 300 MiB |
| Shared Q4 | 295,915,616 bytes; diagnostic JA PPL 39.113896623268 | Above quality target |
| FP32-reference shared Q6 Python/native mean-NLL differences | 1.37e-7 / 1.04e-6 | Two diagnostic documents |
| Quantization-disabled native rotation | Mean-NLL difference 2.63e-7 | Single projection |
| Packed rotated canary Python/native | Mean-NLL difference 3.12e-7 | Single projection |

The initial sandboxed GPU operation crashed in ROCm; the authorized unsandboxed
process passed. No system runtime/environment was modified.

Data frozen: each language has 1,024 train documents, a 256-document train-only
calibration subset, 128 dev/256 test whole Wikipedia articles. Instructions:
32 dev/64 test total, language-balanced. Previously selected pilot articles and
character-5-gram Jaccard ≥0.8 duplicates are excluded. Revision/file SHA-256,
article/text/token IDs and Wikipedia license metadata are retained.

The first GPTQ attempt stopped after 119 projections on FP32 Gram asymmetry.
Measured skew was only 1.36e-7 of matrix magnitude. The corrected code rejects
significant relative skew and symmetrizes floating roundoff before Cholesky;
tests still reject real asymmetry. Failed outputs remain in their original path.

## Entry points

- `preflight_qwen3_gpu.py`: real GPU/full-loss/checkpoint test.
- `prepare_qwen3_ternary_runtime.py`: audited isolated source fork.
- `freeze_qwen3_ternary_data.py`: independent pinned data.
- `run_qwen3_iq3_ternary.py capture/fit/teacher/train`: research stages.
- `evaluate_qwen3_ternary.py`: native article PPL and exact-answer generation;
  final test requires a frozen model hash and generation recipe hash.
- `qwen_acceptance.py`: paired bootstrap, coverage/bytes and instruction gates.

Initial fitting and QAT results must be added from real artifacts. The objective
is not yet accepted; final test has not been used for candidate selection.

## Execution continuation: 2026-10-21

At 19:36 JST, the continuous-two versus fresh-one-plus-one audit failed:
606 checkpoint tensor leaves differed and the exported GGUF bytes differed.
One latent matrix's maximum absolute difference was 5.23e-6. A preceding
provenance rejection did not recur when retried with unchanged inputs; saved
provenances and current package hashes matched. The original failed audit and
its tensor-difference report are retained. QAT initialization now requires
PyTorch deterministic algorithms (errors, not warnings) before GPU operations,
with a cuBLAS workspace configuration for CUDA compatibility. This is a runtime
repair to verify, not a relaxed equality gate or a quality result. A fresh
preflight and replay audit are required before long QAT. The original deadlines
remain 2026-10-22 03:58:21 JST for training/selection and 07:58:21 JST overall.

The runtime-sealed IQ2_M remeasurements exactly reproduce both models' PPLs
in the table below. The protected initial 0.6B candidate also exactly reproduces
EN/JA 60.643666366708/71.292139441073 on independent dev.

At 20:18 JST the remaining resume difference was reduced to one real FP32
`F.linear` call. All 513 saved model tensors, 199 buffers, and its actual input,
effective ternary weight, scale, strides and precision matched. The first
divergence followed layer-0 q projection. Deterministic algorithms alone,
hipBLAS preference alone and zero Lt workspace did not fix fresh-process output.
AMD's [rocBLAS environment reference](https://rocm.docs.amd.com/projects/rocBLAS/en/docs-10.0.0/reference/env-variables.html)
documents `ROCBLAS_USE_HIPBLASLT=0` to select Tensile. Combined with both PyTorch
BLAS preference aliases set to zero **before importing torch**, this made the
isolated GEMM exact across three processes and eight repeats each. The full
model's 513 states, 199 buffers, 44 trace points, resumed-forward logits and NLL
then matched exactly. These are runtime diagnostics, not a completed optimizer
replay or quality result. The formal two-update versus fresh-one-plus-one audit
is rerunning under this policy before any long QAT.

Both GPU entry points now set this policy before importing torch. Library QAT
rejects a conflicting ROCm policy, and checkpoints record torch/HIP/BLAS,
determinism and the relevant environment. Related 27 tests, scoped Ruff/format
and mypy for all three changed source files pass. The first failed audits remain
in `.before-deterministic-v1` and `.before-tensile-v1` directories. Evidence:
`runs/qwen3-iq3-ternary-001/runtime-repro-diagnosis.json`, standalone
`probe-q-gemm.py` and its real operands, and the frozen
`probe-rebuild-state-tensile-v1.py`. Input-sealed exploratory IQ2 comparisons are
in `initial-vs-iq2-dev-bootstrap-v3.json`. Neither the scientific recipe, deadlines
nor the unopened final test changed.

At 20:33 JST the formal fresh-process audit **passed**: the uninterrupted
two-update checkpoint state and the fresh one-plus-one state were exactly
equal, and both hard GGUF exports had identical bytes. The controller verified
the sealed report and started the protected 0.6B seed-42 QAT. Its first two
updates reproduce the audited losses, KL, causal NLL, gradient norms and
scored-token counts exactly. Training has reached update 18. This establishes
the runtime continuation gate for this model/seed; it does not establish
trained PPL, instruction quality, another seed or 1.7B transfer. Evidence:
`qat-resume-protected-0.6B-seed42/RESULT.json`,
`campaign-qat-resume-0.6B-seed42.json`, and
`qat-protected-0.6B-seed42/training.jsonl`. The loaded GPU math DLL paths,
versions and hashes are recorded in `gpu-math-runtime-tensile-v1.json`.

## Completed 0.6B seed-42 QAT — 2026-10-22

The run completed 1,000 updates, including 750 fully hard updates. The frozen
selection rule chose update 750; its three already selected/native-scored
candidates were additionally measured on the original diagnostic IDs:

| Update | Bytes | Old diagnostic JA PPL | Independent native EN PPL | Independent native JA PPL |
| ---: | ---: | ---: | ---: | ---: |
| 750 (preselected best) | 314,213,152 | 28.649033357081 | 45.187878254700 | 41.701894730854 |
| 800 | 314,213,152 | 27.723815309839 | 45.968065383787 | 40.857196899009 |
| 1000 | 314,213,152 | 24.013755745976 | 45.538771333896 | 39.654512962978 |

**The requested legacy size/PPL target is met for this one seed:** the
preselected update-750 model is 299.6570129394531 MiB and its unrounded
diagnostic JA PPL is below 38.64. An additional fresh native process reproduced
the complete diagnostic JSON exactly, with GGUF/IDs/scorer hashes unchanged.
This diagnostic is only **two documents and 226 scored tokens**. No diagnostic
result was used to retune the model or replace the preselected best.

**Full research acceptance is not met.** The independent native PPLs exceed
the IQ3_M EN/JA controls (30.978645/36.984924), and the paired-bootstrap gate
fails. Instruction evaluation was skipped by the frozen PPL-failure gate.
Repeated seeds and final test remain unverified. The generated private ternary
GGUF uses FP32 reference arithmetic; these results do not establish speed or
ordinary llama.cpp compatibility.

Evidence: `completed-06b-seed42-native-summary.json`,
`legacy-target-06b-seed42-replay.json`, the three opened-dev-only diagnostic
JSONs/receipts, and `dev-0.6B-seed42-step{750,800,1000}` in the run root.
The controller has moved to 1.7B. Its full-selected preflight passes for 104
projections/718,602,240 trainable parameters at 10,747,140,608 peak GPU bytes;
fresh-process replay is still pending. To remove the protection-policy confound
from the earlier unprotected comparison, its already frozen protected initial
GGUF (803,289,568 bytes) is being evaluated on the same independent dev.
Original deadlines and the unopened final test remain unchanged.

### Same-protection initial 1.7B control — 2026-10-22

The protected initial 1.7B file is 803,289,568 bytes (766.07663 MiB). Its
independent native EN/JA PPL is **31.663843428736/30.826188603098**, versus
IQ2_M **27.515002270486/32.365543195710**. Thus the measured Japanese PPL
improves while English worsens even after matching the protection policy.
This is before QAT and cannot establish the larger model's trained result.
Against IQ2_M, paired article-bootstrap upper-95 PPL ratios are
1.174435 EN / 0.971835 JA. Both IQ3_M-relative gates fail (upper ratios
1.713927/1.621025, limit 1.02).

For the preselected trained 0.6B step750, corresponding IQ2_M upper ratios
are 0.569207/0.421059; IQ3_M upper ratios are 1.503668/1.155222 and fail.
These are opened independent-dev PPL comparisons, with 128 articles per
language and 10,000 paired resamples, seed42. Candidate/reference GGUF hashes,
score receipts, data, scorer and evaluation fingerprints are checked and
recorded in `current-native-comparison-v1.json`. The different QAT phases and
FP32-reference versus ordinary IQ arithmetic remain explicit confounds;
this is not full cross-model transfer or instruction-quality acceptance.

At 02:10 JST, the 1.7B seed42 formal fresh-process audit also passed: full
checkpoint state and hard GGUF bytes match exactly for continuous-two versus
fresh-one-plus-one updates. Its stage receipt hashes the passing report.
The controller has started 1.7B QAT under the original training/selection cutoff.
This verifies runtime continuation for seed42 of both model sizes; it is not
multiple-seed or trained-quality acceptance. Evidence:
`qat-resume-protected-1.7B-seed42/RESULT.json` and
`campaign-qat-resume-1.7B-seed42.json`.

Both BF16 teacher caches completed all 2,048 training documents. Accepted
raw/nonthinking/thinking counts are 805/682/561 for 0.6B and 843/683/522 for
1.7B; rejected completions retain raw training text rather than truncated chat.
These caches are training inputs, not quality results.

The protected seed-42 0.6B initial file is 314,213,152 bytes (299.66 MiB),
with exactly 50% ternary projection coverage. Its old diagnostic JA PPL is
71.406220334216, versus 174.905365608933 for the matched unrotated targets:
storage passes, quality fails. QAT recovery is still a hypothesis.

Independent dev PPL, 128 articles per language, using the original IQ controls:

| Model | Format | File bytes | EN PPL | JA PPL |
| --- | --- | ---: | ---: | ---: |
| 0.6B | IQ2_M | 331,760,736 | 82.199279 | 102.292982 |
| 0.6B | IQ3_M | 402,878,560 | 30.978645 | 36.984924 |
| 0.6B | Initial protected ternary (FP32 reference) | 314,213,152 | 60.643666 | 71.292139 |
| 1.7B | IQ2_M | 828,885,120 | 27.515002 | 32.365543 |
| 1.7B | IQ3_M | 1,029,365,888 | 19.099720 | 19.460525 |
| 1.7B | Initial rotated ternary, before Q6 protection (FP32 reference) | 739,195,360 | 31.699541 | 31.321252 |

These dev PPLs are distinct from the two-document diagnostic target of 38.64;
the different article sets must not be compared as if they were one score.
The larger model's IQ2_M result does not establish ternary transfer.
The initial candidate is smaller and has lower EN/JA dev PPL than IQ2_M, but
its FP32 reference arithmetic and protected weights are part of that result;
this is not an isolated codec improvement or an instruction-quality pass.
For 1.7B, the initial file is 704.95 MiB with 50.595% ternary projection
coverage. Against IQ2_M, exploratory paired-article bootstrap upper-95 PPL
ratios are 1.17614 EN and 0.98799 JA: Japanese improves while English worsens.
The 0.6B protected candidate's corresponding upper ratios are 0.76111/0.71763.
These opened-dev comparisons do not establish a universal scaling rule; the
1.7B candidate has not yet received the frozen Q6 protection step or QAT.

The actual 101-projection 0.6B QAT preflight passed exact within-process
optimizer replay, training 221,921,280 latent/scale parameters with a recorded
3,938,607,616-byte GPU peak. This is a runtime gate, not quality acceptance.
Fresh-process continuous-two versus one-plus-one verification now runs before
long QAT for **every model/seed**. Its evidence is bound to source files, base,
allocation, teacher manifest, readiness report, data, IQ3_M scores, training
harness and both configurations. A different initialization cannot reuse a
previous seed's passing report. After the controller's type-only correction,
the original runtime results were archived and rechecked, preserving the logs.

Scoped verification: the Qwen suite passes with the private fork's `gguf-py`
on the import path, including the formerly skipped GGUF rewrite test; Ruff and
the eight affected training/evaluation/controller files' mypy checks pass. The method/data
freeze is unchanged and final test remains unopened. The controller is bounded
by the original 24-hour cycle, including elapsed time while it was stopped;
an implementation or a running job is not an accepted compressed model.

An independent code review found stale stage receipts, unsealed replay
directories and model/split-unbound scoring paths. These were corrected before
long QAT. Stage reuse now checks input files, package/scripts and native binary
hashes before and after execution; existing final-test freezes are immutable.
Instruction summaries carry hashed response journals, and reused responses are
regraded against frozen answers. Diagnostic PPL receipts bind the actual GGUF,
token IDs and scorer; both PPL languages must match the requested split.
Earlier preflight/audit artifacts are retained as historical evidence and are
not treated as passing the new gate. The current native build's exhaustive
243-block decode/dot check passed again, all 62,208 decoded floats match Python
exactly, and every generated llama.cpp source hash matches its manifest.

The final targeted review also required generation-side provenance. The new
protocol hashes tokenizer/templates, prompt/evaluator code, tokenizer package
versions, server and native libraries. Previous IQ3_M evaluation directories
were archived and both baselines are being regenerated; no new provenance was
retroactively assigned to old responses. Long-QAT eligibility requires the
actual original IQ3_M GGUF hash. Checkpoint provenance also binds all HF source
files, preventing RoPE/config changes from reusing an earlier optimizer state.
The resulting regression suite has 57 passing tests.

The evaluator uses Transformers 5.15.1/tokenizers 0.22.2 and the GPU teacher
uses 5.17.0/0.23.2. All 4,160 opened train/dev chat sequences per model have
exactly matching token IDs across both environments (also equal across model
sizes). Long-QAT generation identity is checked in the actual CPU evaluator
environment. Original 24-hour budget retention was explicitly confirmed;
`resource-limit-confirmed.json` records the unchanged deadlines.
