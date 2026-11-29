# OpenTernary

> Open-source tooling for researching, calibrating, benchmarking, and eventually deploying ternary LLMs.

**Documentation: [elrdn.github.io/OpenTernary](https://elrdn.github.io/OpenTernary/)** (English / [日本語](https://elrdn.github.io/OpenTernary/ja/)): installation, a 5-minute offline tutorial, concepts, guides and the complete CLI reference.

**OpenTernary** is an experimental CLI-first project for exploring how existing open-weight language models can be converted toward ternary weights such as `{-1, 0, +1}` while retaining as much model quality as possible.

The project begins with **Gemma 4 E2B** as the first research target and focuses on building a reproducible quantization pipeline before attempting a GUI or large-model scaling.

**Qwen3 ternary campaign (closed 2026-10-22):** The [IQ3_M-baseline experiment](docs/research/qwen3-iq3-ternary.md) ended within its original budget with `NOT_ACCEPTED_DEV`. The preselected 0.6B seed42 file meets the old small diagnostic target (299.657 MiB, JA PPL 28.649); independent IQ3_M quality and repeated-seed acceptance remain unmet. The 1.7B run stopped at 100 updates. Claude and other agents should start with the [handoff guide](docs/research/qwen3-iq3-ternary-handoff.ja.md) before planning further work.

**Small-model research (2026-10-20):** A separate [Qwen3-0.6B mixed-GGUF timing pilot](docs/research/qwen3-06b-gguf-pilot.md) compares IQ1_M, IQ2_M, TQ1_0 and IQ3_M with three single-tensor mixtures. It stops before budgeted search; this does not establish quality acceptance or change the Gemma research results below.

> [!WARNING]
> OpenTernary is a research project. Early outputs may be slow, inaccurate, incompatible with common runtimes, or significantly worse than the original model.

Product planning: [CLI Product Roadmap](CLI_ROADMAP.md) covers CLI reliability, backend integration, artifacts, export, and automation. Model-quality research remains tracked in [Research Roadmap](ROADMAP.md) and the [P0–P7 acceptance plan](docs/plans/p0-p7-research-acceptance.md).

**Q4_K_M single-site screen (2026-09-30):** Starting from the saved GGUF Q4_K_M, a [ten-site hard G128 ternary screen](runs/gemma4-q4-ternary-site-screen-20260930-001/FINAL_REPORT.ja.md) found one new-dev passing text-path candidate: `blk.4.attn_v.weight` alone. Its BOS full-document English/Japanese PPL is **26.705/43.733** and instruction accuracy **29/64**, versus Q4_K_M **26.867/44.540** and **28/64**. It also passes the same-backend GGUF BF16 gate; an independent process reproduced both PPL JSONs and all 64 responses. The other 540 GGUF tensors are byte-identical to Q4_K_M. The selected tensor is stored as F16 reconstructed ternary values for evaluation, so this is neither packed ternary inference nor all-205 acceptance. The ordinary token embedding failed an early English screen; final test remains sealed.

**Saved 28-target BOS retest (2026-09-30):** The [saved 28/205 candidate](runs/gemma4-bos-saved28-20260930-001/FINAL_REPORT.ja.md) was rebuilt from all verified hard artifacts and scored on the same full-document BOS new-dev IDs as a fresh HF BF16 control. English/Japanese PPL is **29.92/51.50** versus BF16 **26.72/43.80**, a **11.98%/17.60%** increase. New-dev instruction accuracy is **31/64** versus BF16 **26/64**, with zero collapse, but the PPL and composite gates fail on both fresh-process runs. The earlier 28-target v4/v5 passes remain historical BOS-free results; the new final test remains sealed.

**PPL protocol correction (2026-09-27):** The earlier HF raw-text PPL omitted Gemma 4's BOS; the old llama.cpp strided PPL also reset context across chunks without supplying BOS to most chunks. A new [full-document BOS comparison](runs/gemma4-bos-matched-20260927-001/full_document_v3/FINAL_REPORT.ja.md) measured matched new-dev texts and target tokens: BF16 HF English/Japanese PPL **26.72/43.80**, BF16 GGUF **26.66/43.57**, Q4_K_M GGUF **26.87/44.54**, the all-205 parent hard candidate **2319.83/3123.71**, and R1-U hard candidate **2256.89/2288.36**. Q4_K_M's Japanese PPL rises **2.2186%**, above the 2% limit, and its composite is negative; both all-205 hard candidates fail badly. Earlier PPL values and apparent ternary PPL improvements are specific to the historical BOS-free protocol. At the time of this comparison, the partial v4/v5 candidates had not yet been re-evaluated; the saved 28-target result is reported above.

**Research status recorded on 2026-09-27:** The strongest saved candidate passing the historical matched-BF16 v4/v5 gates still covers **28/205 canonical projections**. The [no-rotation follow-up](docs/research/gemma4-catq-followup-20260927.md) trained four additional all-205 hard candidates: original versus teacher-generated contexts at **24,576 input tokens each**, and joint adjustment with order seeds **43/44 at 1,024 hard updates each**. All four fail the historical dev gate. The context arms score **5/64** instructions; both order-seed arms score **3/64**, against BF16 **26/64**. The generated-context arm has zero collapse but worse English/Japanese PPL than its control under that protocol. Fresh BF16 replay matches the previous PPL aggregation and all 64 response hashes. The [parent pilot](docs/research/gemma4-catq-no-rotation-20260926.md) also remains `FAIL_QUALITY`; old v4/v5 regressions confirm its instruction failure on both splits.

The previous Cayley campaign remains separately stopped at update 1216 with `BLOCKED_RUNTIME_EQUIVALENCE`; the new recipe does not repair or resume that checkpoint. The new final test remains sealed. Research code and data include untracked local files, so Git HEAD alone cannot reconstruct these campaigns. See the [research roadmap](ROADMAP.md) and [Japanese current-state guide](docs/OPEN_TERNARY_GUIDE.ja.md). All-205 quality acceptance, final-test acceptance, independently initialized full-pipeline training seeds, and native packed inference remain unachieved. The order-seed comparison starts from one shared seed42 window initialization.

**初めて読む方・AI向け:** プロジェクトの仕組み、用語、Gemma 4 E2B研究の到達点と未達条件を一冊にまとめた[日本語の現状説明書](docs/OPEN_TERNARY_GUIDE.ja.md)から読むと、以下の進捗記録を追いやすくなります。

**CLI implementation update (2026-09-25):** CLI-0–CLI-8 are implemented and validated with synthetic fixtures, installed Windows/WSL wheels, RX 9070 XT execution, pinned llama.cpp CPU generation, Gemma 4 E2B, TorchAO 0.18.0 INT8 weight-only, and a pretrained tiny Stable Diffusion pipeline. The canonical 205-target Gemma Ternary candidate fails the frozen quality gate, including after independent learned rotations. A learned-rotation mixed-precision candidate with 35 ternary q projections passed v2 validation and an independent v3 test but failed the v4 validation instruction gate. A retrained 200-step version passed v4 validation after saving and reloading, then failed the independent v5 test instruction gate; [the research record](docs/research/gemma4-q35-learned-rotation-20260924.md) gives the measurements and limits. TorchAO passes its single validation gate while using ordinary matmul rather than a certified native INT8 kernel. Native packed Ternary runtime and the project-license decision remain outside the completed CLI implementation. See the [CLI guide](docs/CLI.md) and [implementation/validation matrix](docs/CLI_IMPLEMENTATION_STATUS.md).

**Rotation pilot (2026-09-25):** A saved/reloaded hard-G128 candidate with eight of the 205 canonical targets passed the fixed v4 validation and disjoint v5 test against BF16 on the same RX 9070 XT. End-to-end retraining of the eighth target for 200 steps worsened model quality despite lowering calibration loss. This is a partial research result, not an accepted 205-target model; see the [blockwise research record](docs/research/gemma4-blockwise-hard-ternary-20260925.md).

**Fixed Hadamard follow-up (2026-09-25):** Signed H128/H256/H512/H1024 G128 post-training conversion improved the first 14 targets over no rotation in some cases, but none passed the frozen v4 quality gate. Applying signed H1024 to all 205 targets yielded English/Japanese PPL 7261.13/22939.74 and 0% instruction exact match against BF16 1355.44/1725.48 and 57.8125%. The all-target result is an in-memory screen; no accepted saved/reloaded 205-target candidate exists. Details: [fixed signed Hadamard research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Mixed-geometry follow-up (2026-09-25):** Adding signed H1024 `k_proj` and `up_proj` to the saved eight-target base reached 10 hard-G128 targets. The extra tensors were saved and reloaded, but repeated identical-artifact v4 runs split 2 PASS / 1 FAIL on the instruction gate. This is a fragile pilot, not a stable quality result or 205-target acceptance; see the same research record.

**Eager-attention follow-up (2026-09-25):** The same saved 10-target artifact combination passed matched BF16 comparisons on v4 validation and v5 test with eager text attention on RX 9070 XT. This partial pilot does not change the failed all-205 result; v4/v5 have already been opened, and a new final test is still required. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Eleven-target follow-up (2026-09-25):** Adding signed H1024 layer-2 `up_proj` and reloading its hard-G128 artifact passed eager-attention matched BF16 gates on v4 and v5. The other screened layer-2 `q_proj`/`k_proj` additions failed the v4 instruction gate. This remains an 11/205-target pilot; see the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Twelve-target follow-up (2026-09-25):** A saved layer-2 `o_proj` addition passed the same eager-attention BF16 gates on v4 and v5, with identical summary values on independent reloads of both splits. The three other remaining layer-2 projections failed individual v4 screens. The all-205 target remains open; see the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Thirteen-target follow-up (2026-09-25):** A saved layer-3 `down_proj` addition passed matched eager-attention BF16 gates on v4 and v5 after reload. Combining it with the individually passing layer-3 `o_proj` failed the English-PPL gate. This remains a partial 13/205-target result; the other 192 canonical projections, a new unopened final test, and a native packed runtime remain open. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Seventeen-target follow-up (2026-09-25):** Four fixed signed H1024 layer-4 projections (`q_proj`, `k_proj`, `o_proj`, `up_proj`) were added to the saved 13-target base. The combined hard-G128 candidate passed matched BF16 v4 and v5 quality gates after save/reload; an independent v5 repeat reproduced all summary values and instruction responses. This remains 17/205 canonical projections, with 188 in BF16 and no unopened final test or native packed runtime. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Eighteen-target follow-up (2026-09-25):** Layer-3 `o_proj`, which had failed in combination with `down_proj` on the earlier base, passed after the saved layer-4 additions. The 18-target hard-G128 artifact combination passed matched eager-attention BF16 gates on v4 and v5 after reload; an independent v5 repeat reproduced its summary and responses. This remains 18/205 canonical projections, with 187 in BF16. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Twenty-one-target follow-up (2026-09-25):** Re-screening layer 1 on the saved 18-target base found four individually passing H1024 projections, but their joint 22-target candidate failed the v4 instruction gate. A saved `v_proj`/`o_proj`/`gate_proj` triple brought the passing pilot to 21 targets on v4 and v5; independent reloads passed both splits. The alternative `o_proj`/`gate_proj`/`down_proj` triple failed v5 twice despite passing v4. This remains partial, with 184 canonical projections in BF16, an unopened final test outstanding, and no packed ternary runtime. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Twenty-four-target follow-up (2026-09-25):** Adding all seven layer-5 projections to the saved 21-target base failed v4 PPL gates. Individually, `q_proj`, `k_proj`, and `down_proj` passed; their combined hard-G128 artifact passed matched eager-attention BF16 gates on v4 and v5 after reload. Independent repeats matched both summary values and all instruction responses. This remains 24/205 canonical projections, with 181 in BF16 and no unopened final test or native packed runtime. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Twenty-eight-target follow-up (2026-09-25):** Adding all seven layer-6 projections to the saved 24-target base failed v4 PPL and instruction gates. The individually passing `q_proj`, `k_proj`, `v_proj`, and `up_proj` combination passed matched eager-attention BF16 gates on v4 and v5 after GPU materialization and independent reload. All three saved v5 runs passed, though two instruction responses differed between the first and subsequent runs. This remains 28/205 canonical projections, with 177 in BF16; v4/v5 have been opened, so an untouched final test and a native packed runtime remain outstanding. See the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

**Layer-7 follow-up (2026-09-25):** The seven-projection addition to the saved 28-target base failed v4 instruction quality. Four individual additions passed v4, but all four together failed. A saved/reloaded `q_proj`/`k_proj`/`up_proj` 31-target candidate passed v4 and failed v5 twice on instruction quality. The other v4-passing triple, `q_proj`/`k_proj`/`v_proj`, failed a v5 in-memory screen on English PPL. The strongest saved candidate remains 28/205; see the [research record](docs/research/gemma4-fixed-signed-hadamard-20260925.md).

---

## Install

From PyPI (after the first release), as a command available everywhere:

```bash
uv tool install openternary --python 3.12
openternary setup        # detect the GPU and install a matching PyTorch build
openternary doctor
```

Run `openternary` with no arguments in a terminal (or `openternary ui`) to open the full-screen interface: runs, live job progress, compare, doctor and update in one place. Jobs started there are the ordinary CLI in a child process, so their results, exit codes and JSON are the same as from scripts. Details: [docs/CLI.md](docs/CLI.md#全画面インターフェースtui).

`openternary update` checks PyPI, upgrades, and reinstalls the PyTorch build that `openternary setup` recorded. On Windows it prints the commands to run from a new terminal, because a running `openternary` cannot replace itself.

## Quickstart (core CLI)

**推奨: uv で再現可能な環境を構築**

```bash
git clone https://github.com/ELRdn/OpenTernary.git
cd OpenTernary
uv sync
uv run openternary --help
uv run --frozen openternary doctor --json
uv run --frozen openternary backends list --json
uv run --frozen openternary plan --json
```

開発時チェック:

```bash
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
uv run --frozen mypy src/openternary
```

Fallback (pip):

```bash
pip install -e .
openternary --help
openternary doctor --json
```

**`openternary` をどこからでも使う（推奨）**

`uv sync` だけではコマンドはリポジトリ内の `.venv` にしか入らないため、`uv run openternary ...` で呼ぶか、仮想環境を有効化する（Windows: `.venv\Scripts\Activate.ps1`、macOS/Linux: `source .venv/bin/activate`）。どのフォルダからでも `openternary` と打てるようにするには、リポジトリのフォルダで次を実行する。

```bash
uv tool install --editable . --python 3.12
uv tool update-shell
```

`uv tool update-shell` は初回だけ必要で、実行後にターミナルを開き直す。`--python 3.12` を付けないと、uvはPCにある最新のPythonを選ぶことがある（CIで検証しているのは3.11と3.12）。このコマンドで入るのは本体だけなので、量子化・校正には `uv run openternary ...`（`uv sync --extra ml --extra calibration` 済みの `.venv`）を使うか、`uv tool install --editable ".[ml,calibration]" --python 3.12 --reinstall` で機械学習の依存ごと入れる。`--editable` なので `git pull` した変更はそのまま反映される。依存パッケージが増えた更新のあとは `uv tool install --editable . --reinstall` を実行する。Windowsはコマンド名の大文字小文字を区別しないため `OpenTernary` でも動く。

GPU用のPyTorchは `openternary setup` で入れられる。GPU（NVIDIA / AMD / Apple）を検出して合うビルドを提案し、確認のうえ `openternary` を動かしている環境に入れ、実際のデバイスで動作を確認する（`openternary setup --list` で候補の一覧、`--dry-run` で計画だけ表示）。詳細は [CLI guide](docs/CLI.md) の「PyTorchの環境構築」。

`--json` を付けると、結果のJSON 1行だけがstdoutに出て、人間向けの表示はstderrに回る。ターミナルでは両方が見えるので2回出たように見えるが、`> result.json` のようにリダイレクトすると1行だけが保存される。

- Python 3.12 を推奨（`uv python pin 3.12` で固定、`requires-python >=3.11`）
- `uv.lock` + `.python-version` + `config.yaml` + `environment.json` で再現性を担保

詳細は `docs/ENVIRONMENT.md` を参照。

The core install does not include PyTorch. Tensor conversion requires `[ml]`; optional integrations use `[ml,torchao]` or `[ml,diffusion]`. Keep hardware-specific environments separate. Run `python scripts/validate_cli_offline.py` in an existing development environment for the fixture-only checks; this script installs nothing and uses empty Hugging Face caches.

---

## Why OpenTernary?

Current low-bit LLM tooling is powerful, but the path from:

```text
open-weight model
    ↓
weight analysis
    ↓
ternary conversion
    ↓
calibration / reconstruction
    ↓
benchmark
    ↓
packed deployment
```

is still difficult to explore as a single, reproducible workflow.

OpenTernary aims to make that workflow inspectable and repeatable.

The first goal is **not** to immediately create the smallest possible model.

The first goal is:

> **Make a ternary Gemma 4 E2B that can be generated, loaded, benchmarked, and iterated on reproducibly.**

---

## Project Principles

1. **CLI first, GUI later**
   - Research interfaces change quickly.
   - Stabilize the quantization pipeline before building a desktop/web GUI.

2. **Measure before optimizing**
   - Every conversion must be compared against a fixed baseline.

3. **Quality per byte, not bit-count vanity**
   - Hybrid precision is allowed when it preserves substantially more capability.

4. **Reproducibility**
   - Every experiment should record config, model revision, code commit, hardware, dataset split, and metrics.

5. **Model adapters, not model-specific spaghetti**
   - Gemma 4 is the first target, not the only possible target.

6. **Research claims require evidence**
   - Do not claim CAT-Q, ScaleQ, Bonsai, BitNet, or any paper/framework reproduction unless the implementation has actually been verified against its source.

---

## Initial Scope

### First target

- Gemma 4 E2B instruction model
- Text path first
- Transformer linear layers first
- Embeddings / PLE / LM head / multimodal components handled separately

### First quantization target

Ternary weights:

```text
{-1, 0, +1}
```

with group-wise scaling.

### Initial development order

```text
Inspect
  ↓
Baseline benchmark
  ↓
Naive ternary fake quant
  ↓
Compare
  ↓
Calibration / reconstruction
  ↓
Japanese-focused evaluation
  ↓
Packed export
  ↓
Scale to larger Gemma 4 variants
  ↓
GUI
```

---

## CLI

Commands: `ui` (full-screen interface), `inspect`, `plan`, `doctor`, `setup`, `update`, `backends list/info`, `quantize`, `calibrate`, `benchmark`, `quality`, `evaluate`, `compare`, `export`, `artifacts validate`, `optimize`, `plugins`, `cache list/remove`, and the compatible `cache-info` entry point.

Model-free planning (no download, inference, or output directory):

```bash
openternary plan /path/to/local-snapshot --backend ternary --scheme absmean --json
openternary quantize /path/to/local-snapshot --scale-granularity per_group --group-size 128 --dry-run --json
openternary calibrate --config configs/gemma4-e2b-calibration.yaml --dry-run --json
```

The following is a future model-validation sequence, not evidence that a particular model works:

```bash
openternary quantize /path/to/local-snapshot --device cpu --output runs/cli-ternary
openternary export runs/cli-ternary --format ternary-packed --output runs/cli-packed
openternary export runs/cli-packed --format safetensors --output runs/cli-restored
openternary artifacts validate runs/cli-restored --json
openternary benchmark runs/cli-restored --suite smoke --output runs/cli-smoke
```

`artifacts validate` checks the manifest and file integrity; model reload and quality are separate checks. Packed artifacts require unpacking for inference. GGUF uses an explicitly selected local llama.cpp converter, currently restricted to Llama/Mistral/Qwen2 metadata and floating-point output. Synthetic Llama FP32 has passed pinned llama.cpp CPU validation; other architectures and precisions remain unverified. Full options, JSON/exit-code contracts, and migration notes are in [docs/CLI.md](docs/CLI.md).

---

## Research Stages

### Stage A — Naive PTQ

Purpose: prove the pipeline.

- Load model
- Find quantizable tensors
- Group weights
- Compute scale
- Map weights to ternary values
- Dequantize for fake-quant inference
- Run benchmark
- Save experiment metadata

Performance may be poor. That is acceptable.

### Stage B — Calibration / Reconstruction

Purpose: preserve the original model's internal behavior.

Potential research directions include:

- learnable scale
- learnable threshold
- softened ternarization
- layer/window reconstruction
- teacher/student activation matching
- sensitivity-aware mixed precision

These methods must be implemented and validated incrementally.

### Stage C — Deployment

Purpose: turn research weights into something useful.

- packed ternary representation
- runtime integration
- GGUF or other practical export
- RAM / VRAM / throughput measurement

---

## Repository Structure

```text
OpenTernary/
├─ src/openternary/
│  ├─ cli/
│  ├─ config/
│  ├─ services/
│  ├─ backends/
│  ├─ experiment/
│  ├─ utils/
│  ├─ adapters/
│  ├─ quant/
│  ├─ calibration/
│  ├─ benchmark/
│  └─ export/
├─ configs/
├─ docs/
├─ tests/
├─ pyproject.toml
├─ uv.lock
├─ .python-version
├─ README.md
├─ ROADMAP.md
├─ PROJECT_SPEC.md
├─ ARCHITECTURE.md
├─ RESEARCH_PLAN.md
├─ BENCHMARKS.md
├─ AGENTS.md
├─ EXPERIMENT_LOG.md
└─ CONTRIBUTING.md
```

---

## AI Development Workflow

OpenTernary is initially developed with:

- **DSH — lead development/research agent**
- **Codex — implementation/review sub-agent**

The exact division of responsibilities is defined in [`AGENTS.md`](./AGENTS.md).

High-level rule:

```text
DSH
Plan / Research / Integrate
        ↓
Codex
Focused implementation / tests / review
        ↓
DSH
Merge / benchmark / next experiment
```

No agent should silently modify the experimental target, benchmark protocol, or model scope.

---

## Definition of the First MVP

The first MVP is complete when all of the following work:

- [ ] Gemma 4 E2B can be inspected
- [ ] Quantizable tensors are listed correctly
- [ ] Baseline inference works
- [ ] Baseline benchmark can be reproduced
- [ ] Naive group-wise ternary fake quantization works
- [ ] Quantized model can run inference without NaN/crash
- [ ] Baseline vs ternary metrics can be compared
- [ ] Run configuration is saved automatically
- [ ] At least one Japanese evaluation set is held out from calibration
- [ ] Tests cover core ternary math and tensor mapping

The MVP does **not** require:

- competitive quality
- Bonsai-level results
- complete CAT-Q reproduction
- GGUF export
- GUI
- MoE support

---

## Long-Term Vision

OpenTernary should eventually become a model-agnostic research and conversion toolkit:

```text
Gemma
Qwen
Llama
DeepSeek-style models
Other open-weight LLMs
        ↓
OpenTernary
        ↓
Inspect
Quantize
Calibrate
Benchmark
Export
```

A later GUI can make these workflows accessible without hiding the underlying experiment configuration.

---

## Status

The CLI product status is recorded separately in [CLI_IMPLEMENTATION_STATUS.md](docs/CLI_IMPLEMENTATION_STATUS.md). The research milestones below are historical evidence. Current real-model CLI validation and its limits are in that matrix. All-205 quality remains unaccepted. No-rotation runtime replay passed its recorded checks; the previous Cayley runtime remains blocked.

**Phase 3 — Model-Level Ternarization (bounded sharded fake-quant): CLOSED (2026-08-21)**

* Phase 0 (Foundation) ✅, Phase 1a (Inspection) ✅, Phase 1b (BF16 Baseline v1) ✅, Phase 2 (AbsMean + 2bit-v1) ✅, **Phase 3 (LD-RW per_group + bounded sharded fake-quant) ✅**
* Per-tensor `scale=mean(abs(W))` and per-group LD-RW `last-dim-rowwise-v1` vectorized, zero-branch, `G>=D` → `rows` groups, `00=-1/01=0/10=+1` packed `ceil(N/4)` per-tensor sum, `ideal_ternary_bits≈1.585` vs `packed` vs `scale_overhead` (per_tensor `205*32` vs per_group `14.3M*32`) separated
* Bounded sharded writer `512 MiB` flush-before-add, over-size single allowed, HF `blobs/` symlink dereferenced, content fingerprint MUST vs file hash SHOULD, JSON stores `scale_stats` + `scale_fingerprint` (no scale array)
* Whole-model `e2b-naive-pt` (12 shards, 10.2GB) and `e2b-naive-g128-rw` (14.3M groups, 12 shards) both loadable via `AutoModelForMultimodalLM` and smoke `protocol True` / `result observational different` PASS
* See `ROADMAP.md` for M1–M13 and `EXPERIMENT_LOG.md` for whole-model validation

Current focus:

> Determine the next bounded experiment for instruction-quality failure in the all-205 no-rotation hard candidates. The teacher-context and order-seed follow-up is complete with `FAIL_QUALITY`. Preserve the fixed gates, sealed final test and separately stopped Cayley campaign. The `inspect→quantize→benchmark→compare` CLI pipeline has separate acceptance criteria.

---

## License

The source code is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 The OpenTernary Authors.

- Forks and other redistributions must keep the [NOTICE](NOTICE) file, which names this project as the origin (Apache-2.0, Section 4(d)), and mark files they changed (Section 4(b)).
- The OpenTernary name and logo are **not** licensed under Apache-2.0: see [TRADEMARKS.md](TRADEMARKS.md). Public forks should use their own name and logo.
- Contributions are accepted under the same license (Apache-2.0, Section 5).

The project must not copy code from external implementations until their licenses and attribution requirements have been checked.
