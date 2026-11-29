# OpenTernary Experiment Log

## 2026-09-30 — 保存済み28/205候補のBOS付き全文再評価

[一次報告](runs/gemma4-bos-saved28-20260930-001/FINAL_REPORT.ja.md)。同一new-dev validationの英日各32文書を文書ごとにBOS付き全文で採点。対応HF BF16は英26.71999/日43.79653、保存済み28件は初回29.92093/51.50381、別プロセス再実行29.94983/51.50381。初回のBF16比悪化は英11.9796%/日17.5979%で、各2%上限を超える。指示は28件31/64対BF16 26/64、collapse 0だが、compositeは負で両回`FAIL_QUALITY`。指示の別プロセス反復では64回答中1件が変わり、正答数とcollapseは一致。旧v4/v5の通過はBOSなし方式の履歴。新final_testは開いていない。

## 2026-09-27 — BOS付き全文PPLで旧評価を訂正

同じnew-dev validationの英日各32文書をBOS付きで全文採点した。[採点条件と一次結果](runs/gemma4-bos-matched-20260927-001/full_document_v3/FINAL_REPORT.ja.md)によるBF16 HFの英日PPLは26.71999/43.79653、GGUF BF16は26.65503/43.57359、Q4_K_Mは26.86697/44.54029。Q4_K_Mの日本語悪化は対応GGUF BF16比2.2186%で2%上限を超える。全205親hardは2319.83097/3123.70738、R1-U hardは2256.89430/2288.36278で、対応HF BF16より大幅に悪化した。今回新たに測ったのはPPLであり、指示正答・collapseは既存の同new-dev評価を引用した。以下の旧PPLはBOSなし方式の履歴で、9月27日時点では28/205候補はBOS付き全文で未再評価だった。9月30日の結果は上記。新final_testは封印中。

## 2026-09-27 — No-rotation all-205 follow-up verification

Run: `gemma4-catq-followup-20260926-001`, accumulating the parent campaign's resource budget. Fixed source, G128, identity rotation, int8 codes plus FP32 scales, BF16 eager execution and the original quality gates are retained.

| New-dev candidate | English PPL | Japanese PPL | Instructions | Collapse | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Fresh matched BF16 | 949.591745 | 1769.886862 | 26/64 | 0 | Reference |
| Original-context continuation | 914.929641 | 1123.057783 | 5/64 | 1 | `FAIL_QUALITY` |
| Teacher-generated-context continuation | 1338.845130 | 2043.305858 | 5/64 | 0 | `FAIL_QUALITY` |
| Joint order seed43 | 906.083581 | 1339.045038 | 3/64 | 0 | `FAIL_QUALITY` |
| Joint order seed44 | 1027.241225 | 1304.228194 | 3/64 | 1 | `FAIL_QUALITY` |

The context arms each process 24,576 input tokens from the same 32 train parents, balanced across English/Japanese and text/QA. They perform 178/185 updates and score 4,803/4,013 tokens respectively. The teacher emits 774 tokens with 68.75% EOS rate. Generated answers are behavior targets, not ground truth. The two order seeds each process 164,325 hard tokens in 1,024 updates from the shared seed42 window initialization; they do not constitute independent full-pipeline reproduction. All four hard candidates reproduce PPL aggregation, all 64 response token sequences, source/protocol and untargeted hashes on independent second evaluations. BF16 replay also reproduces the prior PPL aggregation and all 64 response hashes.

Additional checks: 26 math tests; exact new-runner continuous10 versus fresh5+5 replay across 615 trainable tensors; original205 target tensor reads=0 and training-state reads=0 for targetless reconstruction of the parent pilot. Parent v4/v5 regressions both fail instruction and composite gates, with 6/64 and 4/64 instructions against BF16 37/64 and 38/64. Shared-K/V canary evidence and bounded resource adjustments are recorded in the [follow-up record](docs/research/gemma4-catq-followup-20260927.md). The old Cayley stop marker, new final-test seal, paused automation and concurrent Ollama are preserved.

The strongest saved partial remains 28/205. All-205 quality, independently initialized full-pipeline seeds, long-canary convergence, final-test acceptance and native packed performance remain unachieved.

## 2026-09-26 — No-rotation CAT-Q-inspired all-205 campaign

Run: `gemma4-catq-no-rotation-20260926-001`, fixed Gemma 4 E2B source, G128, int8 hard codes plus FP32 scales. The previous Cayley campaign stays stopped separately.

A/B/C canaries and 18 sliding windows produced a saved 205-target artifact. Full-model factor-only adjustment compares the original top-64-plus-tail loss with full-vocabulary KL. The 128-update checkpoint passed the preregistered continuation condition. The pilot then completed **1,024 hard updates / 164,325 non-pad tokens**. Both fresh dev evaluations measured English/Japanese PPL **854.839305/1296.309906**, instruction **4.6875% (3/64)**, collapse **1/64**, against matched BF16 **949.591745/1769.886862**, **40.625% (26/64)**, collapse **0**. Composite is **0.020762449**, but instruction loss of **35.9375 points** and nonzero collapse make the fixed result **`FAIL_QUALITY`**.

After a PC reboot, 205 hard tensors were recovered from saved trainables, with the existing 66 tensors unchanged. The crash cause remains undetermined. Checkpointed replay matched continuous 10 versus fresh-process 5+5 updates, with peak training allocation about 9.32 GB; per-target export peaked at about 0.515 GB. Final-test access remains zero.

Two independent 205-target exports matched manifest SHA-256 `fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`. Two fresh evaluations matched PPL, all 64 answer token sequences, and untargeted parameter hashes. The pilot and evaluation workers finished. Main optimization processed 191,649 non-pad tokens across the compared branches; recorded runtime diagnostics add 11,258. Pilot elapsed time was 2.429 hours, and active campaign artifacts were about 80.49 GiB. Teacher-generated completion calibration, seeds 43/44, old v4/v5 regression for this branch, and final-test acceptance remain unperformed.

Evidence: [campaign report](runs/gemma4-catq-no-rotation-20260926-001/FINAL_REPORT.ja.md), [research record](docs/research/gemma4-catq-no-rotation-20260926.md), [fresh reload checks](runs/gemma4-catq-no-rotation-20260926-001/FRESH_RELOAD_REPORT.json), [resource ledger](runs/gemma4-catq-no-rotation-20260926-001/RESOURCE_LEDGER.json).

---

# Experiment: Phase 1 — BF16 Smoke Inference Baseline v1 (2-run reproducibility)

## Metadata

- Run 1 ID: `02619d17` (dir: `runs/baseline-smoke-cpu-1`)
- Run 2 ID: `02a3...` (dir: `runs/baseline-smoke-cpu-2` — see `environment.json` for full ID)
- Date: 2026-08-20T13:36:42Z (Run1), 2026-08-20T13:43:xxZ (Run2)
- Git commit: `unknown` (no git repo in manual smoke env — `environment.json: git_commit=unknown`)
- Branch: `unknown`
- Agent/operator: manual acceptance (CPU, Windows 11, uv 0.12.5)
- Model: `google/gemma-4-E2B-it-qat-q4_0-unquantized`
- Model revision: `6befbaca7398925921802abd1f277b495b78b738` (local `.../snapshots/6befbaca...`, 10.2 GB)
- Hardware: `AMD64 Family 25 Model 97 / 91.59 GB RAM / gpu_name=none / cuda_available=false` (CPU-only)
- OS: `Windows-11-10.0.26200-SP0`
- Python: `3.12.9` (`.venv`, `uv python pin 3.12`)
- PyTorch: `2.13.0+cpu`
- Torchvision: `0.28.0+cpu`
- Transformers: `5.15.1`
- Pillow: `12.3.0`
- Accelerate: `>=0.30` (via `ml` extra)
- Seed: `42`
- Device: `cpu` (`--device cpu` explicit; `device=auto` now also resolves to cpu on this hardware)
- Dtype: `bf16` exact (`requested bf16 → actual torch.bfloat16`, silent fallback forbidden)

---

## Objective

Freeze the **BF16 Smoke Inference Baseline v1** before any ternarization. Establish the behavioral/inference reference for `Δoutput` and reproducibility fingerprints.

Questions:
- Does the real Gemma 4 E2B checkpoint (1951 tensors, 5.1B params) load via `AutoProcessor + AutoModelForMultimodalLM` on CPU with `bf16 exact`?
- Does `smoke v1` (5 fixed prompts, `thinking=False`, greedy `do_sample=False/num_beams=1/max_new_tokens=64`) produce deterministic `generated_token_ids` across 2 runs?
- Do `protocol_fingerprint` and `result_fingerprint` match across runs (latency variance excluded)?

---

## Hypothesis

CPU BF16 inference with `device_map {"": "cpu"}` and `warmup=1` will succeed, and greedy generation will be deterministic (same `generated_token_ids`).

---

## Configuration

```yaml
# configs/gemma4-e2b.yaml (Phase 1b)
model:
  id: google/gemma-4-E2B-it-qat-q4_0-unquantized
  revision: 6befbaca7398925921802abd1f277b495b78b738
benchmark:
  suite: smoke
  thinking: false
  generation:
    do_sample: false
    num_beams: 1
    max_new_tokens: 64
  warmup: true
seed: 42
device: cpu  # auto now also resolves to cpu on CUDA-unavailable
dtype: bf16
```

`benchmark.json: suite.version=1`, generation `do_sample false / num_beams 1` (no temperature/top_p/top_k).

---

## Calibration Data

- Dataset: N/A (Baseline — no calibration)
- Known contamination risks: `smoke` suite is held-out from calibration by definition.

## Evaluation Data

- Suite: `smoke v1` — `SMOKE_SUITE_VERSION=1`, 5 fixed prompts
  - `smoke.en.short` — `Write a one-sentence greeting in English.`
  - `smoke.ja.short` — `日本語で一文の挨拶を書いてください。`
  - `smoke.ja.summary` — 要約 (OpenTernary文)
  - `smoke.reasoning.simple` — Bloops/Razzies/Loppies
  - `smoke.code.python` — `add(a,b)` code only
- Split: fixed
- Held out from calibration: yes
- Prompt count: 5

---

## Results

### Protocol / Result Fingerprints (FULL — do not truncate)

| Value | SHA-256 |
|---|---|
| `protocol_fingerprint` (suite/version/prompts/thinking/generation) | `sha256:11ac43e68f9bc2079365b224078f4af93dd767c813a0d3d82485c0096507d52d` |
| `result_fingerprint` (prompt ids + generated_token_ids) | `sha256:907fbb73f91d0e97033c59cc1dae65817a9b507d8df4e3b65125a87b9327cfe8` |

Both values read from `runs/baseline-smoke-cpu-1/benchmark.json` and `runs/baseline-smoke-cpu-2/benchmark.json` — **identical across both runs** (protocol and result).

Source files:
- `runs/baseline-smoke-cpu-1/benchmark.json: suite.fingerprint` / `result_fingerprint`
- `runs/baseline-smoke-cpu-2/benchmark.json: suite.fingerprint` / `result_fingerprint`

Log prefixes `sha256:11ac43e68f9...` / `sha256:907fbb73f91...` are truncated displays only — use FULL values above.

### Behavioral (NOT Quality)

This is **BF16 Smoke Inference Baseline** — quality scores (accuracy, perplexity, Japanese HQ) are NOT measured here. Phase 5 will measure quality degradation. `result_fingerprint` change in Phase 2/3 means “deterministic output changed vs BF16 baseline”.

### Efficiency

| Run | total_output_tokens | total_generation_ms | avg_latency_ms | tok/s (output) | model_load_ms |
|---|---:|---:|---:|---:|---:|
| 1 (`02619d17`) | 160 | 33182.37 | 6636.47 | 4.82 | 599.98 |
| 2 | 160 | 31189.11 | 6237.82 | 5.13 | 621.05 |

Latency variance is expected and **excluded from fingerprints**.

Per-prompt Run1 (all 5 output_tokens sum 160): en 8, ja.short 64, ja.summary 33, reasoning 36, code 19 — identical across runs.

### Phase 1a Inspection (for completeness)

- `runs/inspect-smoke-manual/inspection.json`: `tensors 1951 / total_params 5,104,298,467 / quantizable 205 / ratio 0.359605 / BF16 9.5075 GB / text layers 35 / hidden 1536 / vocab 262144`
- `inspection_fingerprint`: `sha256:07fe44eae504218937187b75826a4c780cba2f76a9145fdc38f7efdd4d3a7b01` stable.

### Failures / Diagnostics

Manual smoke failures before dependency fix (each left a `runs/*/metrics.json` with `status: failed` after fix):
- `torch` missing → `ImportError: torch is required` (loud error, `exit 2`)
- `Pillow` missing → `Gemma4Processor requires the PIL library`
- `torchvision` missing → processor import failure
- `device=auto` on CPU-only → `You are trying to offload the whole model to the disk` (fixed by resolving `auto → {"": "cpu"}` when `cuda unavailable`; not auto-falling back to disk_offload)

After `uv sync --extra ml --locked` and `uv add --optional ml pillow torchvision` (`pillow==12.3.0`, `torchvision==0.28.0+cpu`), both runs PASS.

No NaN, no OOM, BF16 exact verified (`requested torch.bfloat16 == actual`).

---

## Qualitative Observations

- All 5 prompts generated plausible outputs (en greeting, ja greetings list, ja summary correct, reasoning correct “No…”, code correct).
- `parse_response` with `prefix=input_ids` preserved.

---

## Interpretation

- ✅ Real Gemma 4 E2B loads and generates on CPU BF16 exact.
- ✅ `smoke v1` suite, `thinking=False`, greedy generation are frozen with fingerprints.
- ✅ 2-run reproducibility PASS at `generated_token_ids` level (stronger than text-only).
- ✅ Behavioral baseline frozen for `Δoutput` in Phase 2/3.
- ❌ No quality claim — do not report “quality degradation X%” from this suite alone.

---

## Next Experiment

**Phase 2 — Ternary Core & Packing Accounting** → see next entry (CLOSED 2026-08-21).

---

# Experiment: Phase 2 — Ternary Core & Packing Accounting (single real tensor roundtrip)

## Metadata

- Run ID: see `runs/2026-08-20_gemma-4-E2B-it-qat-q4_0-unquantized-naive-g128-001` (`phase2_single_tensor_validation.json`)
- Date: 2026-08-21TXX:XX:XXZ (see `environment.json` in same dir)
- Git commit: unknown (manual acceptance env)
- Branch: unknown
- Agent/operator: manual acceptance (CPU, Windows 11, uv 0.12.5, python 3.12.9, torch 2.13.0+cpu)
- Model: `google/gemma-4-E2B-it-qat-q4_0-unquantized`
- Model revision: `6befbaca7398925921802abd1f277b495b78b738` (local `.../snapshots/6befbaca...`)
- Hardware: AMD64 / 91GB RAM / cuda_available=false (CPU-only)
- Seed: 42 (quantization is deterministic, no sampling)
- Tensor: `model.language_model.layers.0.mlp.gate_proj.weight` — shape [6144, 1536] BF16, 9,437,184 params, selection policy `preferred-list-else-lexicographic-first` (sorted 205 quantizable, gate_proj found)

---

## Objective

Validate Phase 2 canonical primitives on one real quantizable Gemma 4 tensor without loading whole model: `quantize_absmean (FP32, device-preserving, zero-branch) → pack (2bit-v1 00/01/10/11) → unpack → dequantize → metrics`. Check G1–G10.

---

## Configuration

```yaml
quantization:
  scheme: absmean-per-tensor
  scale_dtype: fp32
  packing: 2bit-v1  # 00=-1,01=0,10=+1,11=reserved, c0=bits7-6, tail 00, len==ceil(N/4)
metrics:
  packing: vectorized (9M elements)
```

No grouping, no calibration, no benchmark quality.

---

## Results

### Quantization

- `scale = 0.01916767656803131` (FP32 accumulation `mean(abs(W.to(float32)))`)
- `Q ∈ {-1,0,1}` only — histogram zero 0.3257 / neg 0.3373 / pos 0.3369
- `shape preserved` [6144,1536]
- `device-preserving` (CPU→CPU; CUDA path tested in unit tests)
- `round` ties-to-even verified via unit tests `0.50*scale → 0`

### Packing

- `packed_bytes = 2,359,296` (`ceil(9437184/4)`), `packed_bits = 18,874,368`, `logical_2bit_bits = 18,874,368`, `byte_padding_bits = 0` (N divisible by 4)
- `unpack(pack(Q)) == Q` **bit-exact PASS** (flattened compare, strict=True)
- `tail padding 00` canonical, `reserved 11` rejected (unit tests), `len==ceil(N/4)` enforced

### Metrics (tensor diagnostics, not LM quality)

- `mae = 0.008733`, `mse = 0.000175`, `rmse = 0.0132`, `max_abs = ~0.03`
- `cosine_similarity = 0.8782` (non-null; zero tensor would be null)
- `weight_only_compression_ratio = 8.0` (BF16 2byte / packed 0.25byte), `effective = 7.998` inc. scale 4 bytes
- All finite, no NaN/Inf

### Accounting (whole-model estimate via header-only)

- `ideal_ternary_bits = quant_params * log2(3) ≈ 1.585 * N` (alphabet upper bound, not Shannon)
- `packed_weight_bits = Σ ceil(N_i/4)*8` per-tensor sum (NOT total ceil) — bug fixed
- Whole-model: quantizable 205 tensors, `packed_weight_bits` Σ, `byte_padding_bits`, `scale_overhead_bits = 205*32`, `excluded_original_bits` remains BF16

### Determinism / Reproducibility

- Repeat `quantize→pack` on same tensor → identical `codes/scale/packed` PASS
- `inspection_fingerprint` unchanged by Phase 2 (`ternary_estimator` is separate hash) — `test_fingerprint_payload_unchanged` PASS
- `header-only inspect` still no torch import via `accounting` — subprocess PASS

### Failures

- Pre-vectorized pack loop timed out on 9M (Python for-loop) — fixed by vectorized `flat+1` and byte stacking (9M → ~30ms)
- Initial `torch.equal(unpacked, codes)` failed due to shape mismatch (unpacked 1D vs codes 2D) — fixed to flattened compare

---

## Interpretation

- ✅ G1–G10 PASS — AbsMean FP32, dequant, packing, accounting, real tensor roundtrip all validated.
- ✅ Phase 1 inspect/benchmark no regression (pytest 100+ green, ruff/mypy green).
- ❌ No quality claim — tensor metrics ≠ LM quality; Phase 3 will do sensitivity/group-wise.
- Deferred: group-wise packing, full-model fake-quant inference, `compare` CLI, GGUF.

---

## Next Experiment

**Phase 3 — Model-Level Ternarization** → see next entry (CLOSED 2026-08-21).

---

# Experiment: Phase 3 — Model-Level Ternarization (bounded sharded fake-quant)

## Metadata

- Run IDs: `runs/e2b-naive-pt` (`039127a2`, per_tensor) and `runs/e2b-naive-g128-rw` (`5af24de5`, per_group G128 LD-RW)
- Date: 2026-08-21 17:53–17:57 JST
- Git commit: unknown (manual acceptance)
- Branch: unknown
- Agent/operator: manual acceptance (CPU, Windows 11, uv 0.12.5, python 3.12.9, torch 2.13.0+cpu, transformers 5.15.1)
- Model: `google/gemma-4-E2B-it-qat-q4_0-unquantized`
- Model revision: `6befbaca7398925921802abd1f277b495b78b738` (10.2GB, 1951 tensors, 205 quantizable)
- Hardware: AMD64 / 91GB RAM / cuda_available=false (CPU-only)
- Seed: 42
- Benchmark runs: `runs/e2b-naive-pt-bench` (`06179050`, 5.0s avg 6.23 tok/s) and `runs/e2b-naive-g128-bench` (`22c2a0e9`, 10.2s avg 6.25 tok/s)
- Compare runs: `runs/2026-08-21_...-016` (baseline vs pt) and `...-017` (baseline vs g128)

---

## Objective

Prove `whole-snapshot fake-quant` is bounded-memory, sharded, loadable and benchmarkable: per_tensor and per_group G128 LD-RW both produce HF sharded snapshots that load via `AutoModelForMultimodalLM` and complete `smoke v1` without NaN/crash, with `protocol True` and `result observational`.

---

## Configuration

```yaml
# per_tensor
quantization:
  method: naive
  codebook: [-1,0,1]
  scale_granularity: per_tensor
  grouping_scheme: last-dim-rowwise-v1
  group_size: 128  # inactive when per_tensor
  target: {attention: true, mlp: true}

# per_group G128 RW
quantization:
  scale_granularity: per_group
  grouping_scheme: last-dim-rowwise-v1
  group_size: 128
```

Benchmark: `suite smoke v1, thinking false, do_sample false, num_beams 1, max_new_tokens 64, warmup true, dtype bf16 exact, device auto→cpu`.

---

## Results

### Quantization (2 snapshots)

| Snapshot | scale_granularity | quantizable | total_groups | shards | tensor_payload | shard_file | snapshot_total | content FP (short) |
|---|---|---:|---:|---:|---:|---:|---|---|
| `e2b-naive-pt` | per_tensor | 205 | 205 | 12 | 10,208,596,934 | 10,208,849,294 | ~10.3GB inc. tokenizer | `sha256:8e4f8f2d...` |
| `e2b-naive-g128-rw` | per_group LD-RW | 205 | 14,340,096 | 12 | 10,208,596,934 | 10,208,849,294 | ~10.3GB | `sha256:5e6e8885...` |

- Per-tensor `scale_overhead 205*32`, per_group `14.3M*32` (=458M bits) vs `packed_weight_bits` same (per-tensor sum). `packed_estimate.estimated_total_bytes 6,996,416,250` (hypothetical 2-bit packed, not fake-quant size). `fake_quant_artifact` vs `packed_estimate` correctly separated.
- Per-tensor total_groups =205, per_group =14.3M (each `[8,4]` with G2 →16 groups, `[6144,1536]` with G128 →73,728 groups).
- `per_tensor` entries: `scale_fingerprint sha256:…` + `scale_stats {min,max,mean,std(correction=0)}` + `num_groups` + `zero_ratio` + `mae`; no `scales` array (JSON would be 100s MB otherwise). `std` for single scale =0 (not NaN).
- Conversion bounded: peak `O(largest tensor + 512 MiB)` (~805 MB embed + shard), never `O(model)`. `flush-before-add` and single>max over-size shard allowed verified via mock tests. HF `blobs/` symlink dereferenced correctly (test with sibling blobs mock).

### Benchmark (smoke v1, 5 prompts)

| Run | protocol FP | result FP | same as baseline? | output tokens | avg latency ms | load ms |
|---|---|---|---|---:|---:|---:|
| baseline `907fbb73` | `11ac43e...` | `907fbb73...` | — | 160 | ~6300 | ~610 |
| `e2b-naive-pt` `499d390...` | `11ac43e...` | `499d390...` | different (observational) | 156 | 5005 | 699 |
| `e2b-naive-g128` `66e5977...` | `11ac43e...` | `66e5977...` | different | 320 | 10237 | 641 |

- `protocol_match True` for both quantized vs baseline (suite/version/prompts/thinking/generation without model id, so fake-quant model correctly matches baseline protocol). `result_match False` (all 5 prompts token IDs differ — observational, NOT pass/fail per M8).
- No NaN/crash, `outputs finite`, `benchmark.json` valid, `warmup True`.

### Compare

- `compare baseline vs pt` → `protocol True`, `result different`, per-prompt `same False` for all 5, `result_is_pass_fail False` (observational). Same for `baseline vs g128`.
- Content fingerprints differ between per_tensor and per_group (`8e4f...` vs `5e6e...`) and vs source.

### Failures (fixed during Phase 3)

- Initial `safetensors.torch.save_file(dict_of_all_tensors)` would be O(model) — fixed to bounded sharded writer.
- `list[Tensor]` per-group loop would be slow and ambiguous grouping — fixed to LD-RW vectorized.
- `bytes(untyped_storage())` for BF16 sha took 22s per 8MB tensor — fixed to `view(torch.uint8).numpy().tobytes()` 2ms (P0).
- `group_size` from config implying granularity — fixed to explicit `scale_granularity`.
- `result_fingerprint != baseline` as gate — fixed to observational (M8).

---

## Interpretation

- ✅ M1–M13 PASS — Whole-model fake-quant is bounded, sharded, deterministic, loadable, benchmarkable, comparable.
- ✅ `inspect→quantize→benchmark→compare` pipeline now stable; `v0.1 Ternary Hello World` CLOSED.
- ❌ No quality claim — smoke is behavioral, not quality. Perplexity/MMLU/Japanese HQ are Phase 5.
- Deferred: per_group group-size sweep (32/64/256), MLP vs Attention sensitivity, mixed precision, calibration.

---

## Next Experiment

**Phase 4 — Calibration / Reconstruction** — teacher/student activation capture, reconstruction loss, learnable scales.

---

## Research update: Gemma 4 canonical-205 joint training and resume diagnosis (2026-09-26)

**Sources:** [campaign report](runs/gemma4-global-t3-20260926-001/FINAL_REPORT.ja.md), [runtime diagnosis](runs/gemma4-global-t3-diagnosis-20260926-001/DIAGNOSIS_REPORT.ja.md), and their machine-readable manifests. This is a record of an experimental run, not a Phase 4 or P7 acceptance claim. The local research implementation/data are partly untracked and cannot be reconstructed from HEAD alone.

- Target: fixed `google/gemma-4-E2B-it-qat-q4_0-unquantized` revision, canonical 205 Linear projections, fixed learned Cayley rotations, G128 symmetric hard codes, and rank-8 correction inside rounding. Full-model loss used temperature-2 teacher top-64-plus-tail KL and `0.1 ×` next-token CE. Seed 42; RX 9070 XT; BF16/eager.
- Data boundary: new train 2,000 documents and new dev 320 documents; teacher cache completed. New `final_test` was sealed with access count 0. Earlier v4/v5 screens belong to the separate partial-candidate research line.
- Hard smoke bundles: scale-only after 2 updates and rank-8 after 8 updates were independently reloaded and both failed the new dev gate. Against BF16 English/Japanese PPL `949.5917/1769.8869` and instruction `40.625%`, rank-8 measured `3213.2230/1612373.6950` and instruction `0%` with collapse `63/64`.
- Long rank-8 pilot: paused at update **1216**, **191,498 non-pad tokens**, last-update lambda `0.7295303`, and **0 hard-only updates**. This checkpoint's hard-dev quality is **not evaluated**. The strongest earlier saved partial candidate remains 28/205; this pilot did not reach that quality result.
- Resume gate: the original 40-update comparison matched rows/cursors but had KL max delta `0.100284`, CE max delta `0.121163`, and gradient-norm max delta `0.276335`. The follow-up used 12 independent diagnostic processes. Matching checkpoint parameters, optimizer, RNG, input, and teacher cache still produced different FP32 rotation results at layer-0 `q_proj`. A diagnostic FP64 Cayley product matched five full-model forwards, but one backward and post-step parameter hash differed. The exact cause of the remaining backward difference is unlocalized.

**Decision:** `BLOCKED_RUNTIME_EQUIVALENCE`, `QUALITY_NOT_ACCEPTED`, and `FINAL_TEST_SEALED`. The original FP32 rotation operator is locally identified as a source of divergence; this does not verify resume or justify a training restart. No rank-16 training, pilot hard-dev candidate selection, independent final test, or additional training seeds were run. The next check is exact fixed-recipe full-model forward, backward, and one-update replay before 10-vs-5+5 interrupted replay.

---

## Template (copy for next experiment)

## Metadata

- Run ID:
- Date:
- Git commit:
- Branch:
- Agent/operator:
- Model:
- Model revision:
- Hardware:
- OS:
- Python:
- PyTorch:
- Seed:

## Objective

## Hypothesis

## Configuration

```yaml
model:
quantization:
calibration:
benchmark:
```

## Calibration Data

## Evaluation Data

## Results

### Quality

| Metric | Baseline | Experiment | Delta |
|---|---:|---:|---:|

### Japanese

### Efficiency

### Quantization Diagnostics

## Qualitative Observations

## Failures / Errors

## Interpretation

## Next Experiment

---

## 2026-10-20 — Qwen3-0.6B mixed-GGUF timing pilot

**Status:** `PILOT_COMPLETE_BUDGET_REQUIRED`; quality improvement not accepted.
This is a separate small-model PTQ study and does not resume a Gemma campaign.

- Source: `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`;
  pinned llama.cpp `e6ab7c1a41054a888ada952eab4c886444c2f5ad`, Ryzen 9 7900X,
  Ubuntu WSL CPU, 12 threads. No QAT or custom GGUF type.
- Controls: BF16, self-built IQ1_M, TQ1_0 and IQ3_M, plus three IQ1_M mixtures
  replacing only layer-0/14/27 `ffn_up.weight` with TQ1_0. Shared original BF16
  input and calibration-only imatrix; no requantization of an existing low-bit model.
- Article-disjoint EN/JA data: 64 calibration, 16 dev and 16 confirmation documents
  per language. Pilot scoring uses only two dev documents and two QA instructions
  per language, with thinking/nonthinking measured separately at seed 42.
- BF16 EN/JA PPL: 33.5225/27.8199; IQ1_M: 3195.5745/10548.4611;
  IQ3_M: 39.5398/38.6442. Each mixture saves 24 KiB, but none meets the quality
  conditions. The best pilot mixture by geometric-mean PPL is layer 14:
  3213.1235/9071.5245, with 0/4 exact answers in both modes. IQ1_M generation
  truncates on all eight cases, so instruction non-regression remains invalid.
- CPU HF/GGUF scorer cross-check passes the 0.02 mean-NLL numerical tolerance;
  max observed delta is 0.010171. Fresh-process layer-14 replay exactly matches
  both PPLs and all eight response texts, predicted-token counts and grades.
  Other 310 tensor payloads are byte-identical to IQ1_M in each mixture.
- Validation: 9 new and 2 related existing tests pass; scoped Ruff/format, mypy
  and warning-clean C++ compilation pass. No Git commit or push.
- Estimated single-tensor full-dev PPL screen: 21 trials ~25.4 minutes, 98 ~1.98h,
  392 ~7.91h, excluding combinations, generation and confirmation. No search
  budget has been selected; confirmation evaluation count stays zero.

Evidence: [research record](docs/research/qwen3-06b-gguf-pilot.md),
[run report](runs/qwen3-06b-gguf-pilot-20261020-001/REPORT.md), and the neighboring
`RESULT.json`, `tensor_inventory.json`, `hf-scorer-parity.json`, `REPLAY_AUDIT.json`
and manifests. The pilot does not establish general benchmark quality or GPU speed.

### 2026-10-20 — IQ2_M comparison added

- Added the self-built IQ2_M control under the exact same source, imatrix,
  frozen pilot IDs/prompts, CPU backend and seed 42. Original seven-model
  aggregate artifacts are saved with `.before-IQ2_M` suffixes.
- IQ2_M: 331,760,736 bytes (316.39 MiB), EN/JA PPL 91.1429/99.9513;
  exact answers 0/4 nonthinking and 0/4 thinking. Truncation is 3/4 and 4/4,
  respectively, so the fixed 80% completion requirement fails in both modes.
- IQ2_M is 17.65% smaller than IQ3_M, but PPL and instruction results remain
  worse in this pilot. Quantization: 33.985 seconds. This does not establish
  general quality from two documents per language and four prompts per mode.
- Nine scoped tests and Ruff/format checks pass. Existing per-model results
  remain unchanged; confirmation evaluation count remains zero. No search,
  GPU comparison, commit or push was performed.

## 2026-10-21 — Qwen3 IQ3-baseline execution and evidence gates

**Status:** implementation/runtime checks pass; compressed-model quality remains
unaccepted. Original 24-hour resource limit remains in effect.

- BF16 teacher caches for 0.6B and 1.7B completed all 2,048 train documents
  each. Raw/nonthinking/thinking coverage passed; truncated teacher completions
  were rejected and retained as raw train text instead.
- Initial protected 0.6B candidate: 314,213,152 bytes (299.66 MiB), 50% single-plane
  ternary projection coverage. Old diagnostic JA PPL 71.406220334216 fails
  the unrounded 38.64 target. Independent dev EN/JA PPL is 60.643666/71.292139,
  versus IQ2_M 82.199279/102.292982 and IQ3_M 30.978645/36.984924. The candidate
  explicitly uses FP32 reference arithmetic; speed and isolated codec gains
  are not established.
- Actual 101-projection/221,921,280-parameter 0.6B preflight passed within-process
  optimizer replay; GPU peak 3,938,607,616 bytes. Fresh-process continuation is
  a separate prerequisite before long QAT for every model/seed.
- Independent static review exposed stale receipt/replay reuse and score/model
  identity gaps. Stage receipts now bind inputs, source/code and native files;
  audit inputs are sealed before worker execution. Long QAT verifies original
  IQ3_M identity, dev split, data/config and generation runtime. Checkpoints bind
  all source files. PPL, instruction journals and diagnostics are hashed against
  their actual model/protocol; final-test freeze cannot be replaced on resume.
- IQ3_M baseline directories without generation fingerprints were preserved and
  both native baselines are regenerating under the new protocol. Existing teacher,
  fit and failed/interrupted audit artifacts remain preserved. Final test stays sealed.
- Validation: 57 scoped tests pass; Ruff/format and mypy for eight affected
  source files pass. Current native exhaustive decode/dot passes 243 blocks,
  all 62,208 decoded floats exactly match Python, and generated llama.cpp source
  hashes match the pinned manifest. No Git commit or push.

Evidence and limits: [research record](docs/research/qwen3-iq3-ternary.md),
`runs/qwen3-iq3-ternary-001/campaign-progress.json`, teacher manifests,
`qat-preflight-protected-0.6B-seed42.json`, and archived prior audit directories.

### 2026-10-21 20:18 JST — Fresh-process FP32 GEMM diagnosis

- The strict checkpoint/GGUF replay failed both before and after enabling
  deterministic algorithms; failed outputs are retained. No long QAT was allowed.
- State/buffer and per-layer hashes reduced the difference to a real layer-0
  q-projection `F.linear` with identical input/effective weight/scale/stride.
  Its isolated replay varied across processes even with zero Lt workspace.
- Selecting rocBLAS/Tensile before torch initialization, including
  `ROCBLAS_USE_HIPBLASLT=0`, made three isolated processes/eight repeats each
  exact. Full-model 513 state tensors, 199 buffers, 44 trace points, logits and
  NLL then matched. The formal full optimizer/checkpoint audit is rerunning;
  this diagnostic is not quality or final-test acceptance.
- GPU entry points enforce the startup policy; checkpoints bind actual math
  runtime/environment. Related 27 tests, Ruff/format and mypy for three affected
  source files pass. Both models' IQ2 PPLs and the protected 0.6B initial PPLs
  reproduce. The original 24-hour deadline remains unchanged.
- Evidence: `runtime-repro-diagnosis.json`, real `q-proj-gemm-operands.safetensors`,
  `probe-q-gemm.py`, `probe-rebuild-state-tensile-v1.py`, and
  `initial-vs-iq2-dev-bootstrap-v3.json` inside the Qwen campaign run.

### 2026-10-21 20:33 JST — Formal resume gate passed; 0.6B QAT started

- Continuous two-update versus fresh one-plus-one checkpoint states are exact;
  exported GGUF bytes are exact. The controller's sealed stage receipt matches
  the passing audit report. The original equality requirement was preserved.
- Protected 0.6B seed-42 QAT started and reached update 18. The first two actual
  updates exactly reproduce the audited losses/KL/NLL/gradient norms/token counts.
  Trained quality, repeated seeds and 1.7B transfer remain unverified.
- Evidence: `qat-resume-protected-0.6B-seed42/RESULT.json`, its campaign receipt,
  `qat-protected-0.6B-seed42/training.jsonl`, and the loaded-DLL hash snapshot
  `gpu-math-runtime-tensile-v1.json`. Original deadlines and final-test seal hold.

### 2026-10-22 — 0.6B seed42 completed; legacy target met, full quality fails

- Completed 1,000 QAT updates (750 hard). The frozen rule selected update 750.
  All three selected GGUFs are 314,213,152 bytes (299.657 MiB).
- Original diagnostic JA PPL: step750 28.649033357081, step800 27.723815309839,
  step1000 24.013755745976. Each meets the unrounded 38.64/300 MiB target.
  A fresh native process exactly reproduced the complete step750 score JSON;
  model/IDs/scorer hashes were unchanged. The diagnostic covers only two
  documents/226 scored tokens; it did not drive retuning or reselection.
- Independent native EN/JA PPL: step750 45.187878/41.701895,
  step800 45.968065/40.857197, step1000 45.538771/39.654513. All fail the frozen
  IQ3_M paired quality gate. No instruction-quality or final-test pass is claimed.
- Evidence: `completed-06b-seed42-native-summary.json`,
  `legacy-target-06b-seed42-replay.json`, diagnostic scores/receipts and per-step
  native-dev directories. Controller proceeds to 1.7B; its preflight passes,
  fresh replay is pending, and the same-policy protected initial control is
  under native dev evaluation. Original 24-hour resource limit remains.

### 2026-10-22 — Same-protection 1.7B initial control measured

- Protected initial 1.7B: 803,289,568 bytes (766.07663 MiB), native independent
  EN/JA PPL 31.663843428736/30.826188603098. Against same-data IQ2_M
  27.515002270486/32.365543195710, Japanese improves but English worsens.
  This initial control has not undergone QAT; the trained transfer remains open.
- Paired article-bootstrap upper-95 PPL ratios vs IQ2_M are 1.174435/0.971835;
  vs IQ3_M 1.713927/1.621025 fail the 1.02 gates. The preselected trained 0.6B
  step750 has upper ratios 0.569207/0.421059 vs IQ2_M, but
  1.503668/1.155222 vs IQ3_M and fails. Each uses 128 articles/language,
  10,000 resamples and seed42; arithmetic and QAT-phase differences are explicit.
- Evidence: `eval-protected-initial-1.7B-v1` scores/receipts and
  `current-native-comparison-v1.json`, including model/protocol/input hashes.
  No final test was opened and no selection or training recipe was changed.

### 2026-10-22 02:10 JST — 1.7B formal replay passed; QAT started

- The 1.7B seed42 continuous-two/fresh-one-plus-one audit passes both full
  checkpoint-state equality and GGUF-byte equality. Its campaign receipt's
  output hash matches the audit report. Controller moved to 1.7B QAT.
- This establishes runtime continuation for both model sizes at seed42 only.
  Trained 1.7B quality, other seeds and final test remain unverified. The
  original 03:58:21 training/selection cutoff is unchanged.
- Evidence: `qat-resume-protected-1.7B-seed42/RESULT.json`,
  `campaign-qat-resume-1.7B-seed42.json`, and the 1.7B training stage log.

### 2026-10-22 03:58 JST — Original deadline reached; campaign closed

- Controller ended with `NOT_ACCEPTED_DEV`; no dev-passing seeds for either
  model, zero final-candidate test evaluations. At 03:58:42 JST no experiment
  processes remained. No new training/selection or deadline extension.
- Preselected 0.6B seed42 step750 meets the original small diagnostic target:
  299.6570129394531 MiB, JA PPL 28.649033357081, fresh native JSON exactly
  reproduced. Two documents/226 scored tokens do not establish broad quality.
  All three evaluated 0.6B candidates fail the independent IQ3_M PPL gate.
- 1.7B ended at step100, hardness0.4, zero hard-only updates. The committed
  checkpoint-1.pt hash matches its pointer; eligibility requires step450.
  Only GPU dev50 is complete; dev100 did not complete. Trained transfer and
  seeds43/44 remain unverified/unperformed. Final test remains unopened.
- Existing evidence hashes (44 files) and the diagnostic replay were verified.
  Reports: `E:/OpenTernary/runs/qwen3-iq3-ternary-001/FINAL_REPORT.ja.md`,
  `FINAL_RESULT.json`, `final-evidence-integrity-v1.json`,
  `final-checkpoint-integrity-1.7B-seed42.json`, `final-runtime-state.json`.
  Original artifacts, failure logs, Git state and environment were preserved.

### 2026-10-22 — Status capture and cross-agent handoff

- User requested a current report, Guilduo task record and documentation for
  Claude/other agents. Added `docs/research/qwen3-iq3-ternary-handoff.ja.md`
  with reading order, results, exact artifact/checkpoint paths, runtime/provenance
  pitfalls, read-only inspection commands and a copyable next-agent prompt.
- README and the research record now point to the handoff. At 20:34 JST the
  final result's nine evidence hashes still matched, no target Python workers
  remained, and the heartbeat was PAUSED. No training or evaluation was started.
- Updated existing Guilduo OT-01 (`quest-ef0a9afa-84b4-4c53-af7b-943545dc5280`)
  with the limited single-seed diagnostic success, IQ3 quality failure, partial
  1.7B training and next action. Readback confirmed persistence. Its existing
  schedule, assignee and acceptance criteria were preserved; it remains active.
  Record: `E:/OpenTernary/runs/qwen3-iq3-ternary-001/handoff-guilduo-record.json`.
- Documentation only; no new implementation tests or benchmarks were run.
  Existing final reports, models, final-test seal and Git state were retained.
