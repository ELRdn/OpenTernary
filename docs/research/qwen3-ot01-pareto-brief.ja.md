# OT-01 Codex指示書：Qwen3 0.6B サイズ×品質パレート比較（CPUのみ）

作成: 2026-10-22 DSH（Scarlet）。ユーザー決定: CPUのみ / 同サイズ品質優位で判定 / Qwen3は検証用・本線Gemma 4 E2B。
本書の「判定ルール」は**結果取得前の事前登録**。実行開始時に本書のSHA256を新runルートの `PREREGISTRATION.json` に記録し、以後変更しない。

## Task

既存QAT750 ternary候補が、同等以下バイト数の最良PTQ量子化に対して品質優位かを、凍結devで判定する。

## Context

- 前提資料: `docs/research/qwen3-iq3-ternary-handoff.ja.md`、`E:\OpenTernary\runs\qwen3-iq3-ternary-001\FINAL_REPORT.ja.md`
- 候補: `qat-protected-0.6B-seed42/hard-750.gguf`（314,213,152 B, SHA256 `bd24a69e…9dbb`）。800/1000は参考値のみ、判定に使わない。
- 未測定の強力な対照: `shared-Q4-0.6B.gguf`（295,915,616 B、候補より小さい）。旧2文書診断のみで独立devは未測定。300MiB達成がternaryではなく埋め込み/head共有によるものかを切り分ける。
- 候補はFP32参照演算、IQ対照は通常演算で測定済み。演算差が未分離。

## Arms（0.6B、全て同一BF16 source・同一train-only imatrix）

| 群 | arm |
| --- | --- |
| 基準 | BF16（`converter-shared-BF16-0.6B.gguf`） |
| PTQ 共有あり | Q8_0, Q6_K(既存), Q4_K_M, Q4(既存shared-Q4), Q3_K_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_XS |
| PTQ 共有なし | 既存 IQ3_M / IQ2_M / duplicated-Q4 |
| 候補 | QAT750 |
| 演算対照 | IQ3_M, IQ2_M, shared-Q4 を `openternary.reference_f32` 経路でも測定。forkが非対応なら「非対応」と記録し回避実装しない |

新規PTQ生成は既存 `export-shared-Q4` と同じ手順・forkを使う。imatrixは過去IQ対照と同一ファイル（hashで確認）。dev/testデータをimatrixに使わない。

## Metrics

1. 独立dev PPL EN/JA：既存 `scripts/evaluate_qwen3_ternary.py`、凍結128記事×2言語、同一IDs/scorer hash。
2. BF16比 KL：mean KLD、p99 KLD、top-1一致率（同dev、`llama-perplexity --kl-divergence` 相当、BF16 logits基準は1回生成しhash記録）。
3. ファイルbytes（主サイズ指標）、peak RSS。
4. PTQ armのみ `llama-bench` CPU pp512/tg128。候補はFP32参照経路のため速度は「N/A（未最適化経路）」と明記。
5. 外部整合: IQ3_M 1armのみ llama.cpp本家ビルドでdev PPLを再測し、forkとの差を記録。

## 判定ルール（事前登録・変更禁止）

- C = bytes ≤ 314,213,152 のPTQ armのうち、EN/JA dev PPL幾何平均が最小のもの（演算対照armは選定対象外）。
- 既存の paired article bootstrap（10,000回, seed42）で 比 = PPL(QAT750)/PPL(C) を言語別に算出。
- **優位**: EN・JA両方で片側95%上限 < 1.00、かつ mean KLD が C より低い。
- **劣位**: EN・JAいずれかで片側95%下限 > 1.00。→ Qwen3 0.6B本レシピのternary線を凍結し、改善案（codec分離対照・QAT予算スイープ等）を別Quest提案として記すのみ。
- **不確定**: 上記以外。追加計算はせず不確定として報告。
- 補助: 演算対照で通常演算との差が比で0.01超なら、その旨を結論に併記（判定は変えない）。

## Do not change

- 旧run `qwen3-iq3-ternary-001` の成果物（読み取りのみ。新runは `E:\OpenTernary\runs\qwen3-ot01-pareto-001`）
- GPU学習・QAT・候補の再選択・final test開封
- Git操作、凍結config、`qwen_acceptance.py` の判定ロジック
- 環境/DLL

## Acceptance criteria

- 全armについて bytes・EN/JA PPL・KLD3指標・RSS（PTQは速度も）が `RESULT.json` に入力hash付きで揃う。欠測はarm名と理由を明記。
- 判定ルールを機械的に適用した結果（優位/劣位/不確定）と C の名前・比・CI。
- `REPORT.ja.md`：パレート表（bytes昇順）と1枚のbytes×PPL図、根拠と推測の区別、未検証事項。
- BF16/IQ3_M/IQ2_M のdev PPLが旧runの既存値と一致（不一致なら停止して報告）。

## Tests to run

新規コードを書いた場合のみ、その最小テストと Ruff/format。既存 `tests/test_qwen_acceptance.py` を壊さない。

## Expected output（Codex返却）

```text
Summary:
Files changed:
Tests:
Risks:
Open questions:
```

完了後、Guilduo OT-01 の nextAction を判定結果へ更新する（期限・担当は変更しない）。
