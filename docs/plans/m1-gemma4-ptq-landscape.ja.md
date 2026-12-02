# M1 計画案：Gemma 4 E2B の PTQ 地形図（bytes × 品質）

作成: 2026-11-29 DSH（Scarlet）。状態: **承認済み。P7（QAT 3 系列比較）まで完了、次は P6（総まとめ）**（2026-11-30。P5 の CPU 速度測定は取りやめ）。上位計画は [roadmap-2026-12-same-size-ptq.ja.md](roadmap-2026-12-same-size-ptq.ja.md)。

**2026-12-02 の方針再決定により、M1 は P6 で閉じる**（新ロードマップの D0）。E2B の研究はここで止め、以後は [roadmap-2026-12-direction-reset.ja.md](roadmap-2026-12-direction-reset.ja.md) に従う。

## 1. 目的

三値候補が超えるべき「同じbytesで最良のPTQ」の線を、Gemma 4 E2B で実測する。

あわせて、以後のすべての候補を同じ方法で同じ図に載せられる測定パイプラインを固定する。M1では学習を行わない。

## 2. 前提として確認した事実（2026-11-29）

| 項目 | 値 |
| --- | --- |
| ソース | `google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca`。BF16 GGUF は 9,273,528,416 B、Q4_K_M は 3,416,120,416 B |
| パラメータ | 4.63B。うち `per_layer_token_embd` が 2.35B、205投影が 1.84B（Q4_K_M で約 1.10 GB） |
| llama.cpp | 固定 commit `c9064dde`（Gemma 4 対応）。`--tensor-type` / `--tensor-type-file` によるテンソル単位の型指定、`--token-embedding-type` に対応 |
| CPU速度（既存実測） | Ryzen 9 7900X、Q4_K_M で pp128 約 308 t/s、tg64 約 19 t/s |
| 現行 new-dev | BOS付き全文、EN/JA 各32文書、各約4.9k token。BF16 GGUF 26.66/43.57、Q4_K_M 26.87/44.54 |
| ディスク空き | E: 212 GB、D: 31 GB、C: 32 GB。M1 の作業は E: に限定する |

## 3. 作る図

| 図 | 内容 | 参考画像との対応 |
| --- | --- | --- |
| G1 | PPL悪化率（%、対数軸）× bpw。EN/JA別、imatrix の有無別 | 1枚目 |
| G2 | 日本語タスクの平均スコア（エラーバー付き）× 量子化方式 | 2枚目 |
| G3 | imatrix の校正データ別スコア | 3枚目（任意。M1b） |
| G4 | 異常応答（非日本語の応答・無限反復）の件数 | 4枚目 |
| G5 | 速度（tg/pp t/s）× ファイルサイズ。CPU と Vulkan | 5枚目 |
| **G6** | **全語彙KL × bytes。比較Bの全体ラダーと、比較Aの「205投影だけ変えた」ラダーを重ねる** | OpenTernary独自。三値候補を載せる本命の図 |

## 4. 対象（arm）

### 4.1 比較B：ファイル全体のラダー

IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, Q2_K_S, Q2_K, IQ3_XXS, IQ3_XS, IQ3_S, IQ3_M, Q3_K_S, Q3_K_M, Q3_K_L, IQ4_XS, IQ4_NL, Q4_0, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0, TQ1_0, TQ2_0。基準は BF16。

- imatrix ありは、imatrix が効く型（IQ系、Q2〜Q4_K）について作る。
- imatrix の入力は train 分割のみとする。dev / 生成評価 / final test は使わない。

### 4.2 比較A：205投影だけを変えるラダー

- 205投影（attn q/k/v/o、mlp gate/up/down）だけを IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ2_M/IQ3_XXS/IQ3_S/IQ3_M/Q4_K、素朴な TQ1_0/TQ2_0 にする。
- それ以外のテンソルは Q4_K_M と byte 一致させ、tensor ごとの hash で照合する。
- 概算サイズ（Q4_K_M 以外の部分 約 2.32 GB ＋ 投影部分）:
  - IQ3_M 約 3.16 GB
  - TQ2_0 約 2.79 GB
  - TQ1_0 約 2.71 GB
- 三値手法の勝負所は、**TQ1_0〜TQ2_0 のbytesで IQ2_XXS〜IQ2_M に勝てるか**。上限の目安は IQ3 系。

## 5. 指標

1. **PPL:** 既存のBOS付き全文 scorer で測る。BF16 と Q4_K_M の既存値を再現できなければ停止する。
2. **KL:** BF16 に対する全語彙KL（T=1）。mean / p99 / top-1一致率を、PPL と同じ予測位置で測る。BF16 の logits は1回だけ保存する（llama.cpp 形式の uint16 で、約 0.5 MB/token）。
3. **日本語タスク（G2/G4）:** 次の2案のいずれか（§8 判断2）。
   - 案a: 公開の日本語指示タスク100問を、LLM-judge で1〜5点に採点する。
   - 案b: 既存の64問の正答判定（無料）。
   - 非日本語の応答と無限反復は、規則ベースで数える。
4. **速度:** llama-bench の pp512/tg128。CPU は12スレッド、Vulkan は 9070 XT。ほかのジョブと並列にしない。
5. **サイズ:** ファイル bytes を主指標にし、peak RSS も併記する。

## 6. 手順

| 段 | 内容 | 完了・停止条件 |
| --- | --- | --- |
| P0 準備 | 新run `E:\OpenTernary\runs\gemma4-ptq-landscape-001`。llama.cpp `c9064dde` を CPU と Vulkan の別出力先にビルド。`PREREGISTRATION.json`（arm・指標・KL定義・CI・同点処理）を固定 | ビルドとhashが揃うこと |
| P1 測定器 | BF16/Q4_K_M の既存PPLを再現。KL自己比較が0になることを確認。BF16 logits を保存 | 不一致なら停止 |
| P2 比較B | 量子化 → 測定 → hash記録 → 削除、の順に1 armずつ実行 | 全armのRESULT。欠測は理由を記録 |
| P3 比較A | テンソル指定ファイルで同じ流れを実行。Q4_K_M部分のbyte一致を照合 | 不一致のarmは無効にする |
| P4 生成評価 | 代表12 arm（BF16, Q8_0, Q6_K, Q4_K_M, Q4_0, IQ4_XS, IQ3_M, IQ3_XXS, IQ2_M, IQ2_XXS, TQ2_0, 比較A-IQ2_M）× 3回 | 生成ログとスコア |
| P5 速度 | 全armを CPU と Vulkan で測る | — |
| P6 図と報告 | G1〜G6、パレート表、三値が超えるべき線（bytes別の最良PTQ） | `REPORT.ja.md` |

## 7. コストとディスク

| 項目 | 見積もり | 備考 |
| --- | --- | --- |
| ディスク（ピーク） | 約 40〜60 GB | BF16 9.3 GB ＋ 作業中の2〜3 arm ＋ BF16 logits（約 5 GB。dev を拡大すると約 26 GB）。全armを残すと約 70〜100 GB になるため、測定後に削除する。Q4_K_M、IQ3_M、IQ2_M、TQ2_0 とパレート上のarmだけ残す。E: の空き 212 GB に収まる |
| CPU時間 | 半日〜1日 | 量子化は1 armあたり数分。PPL+KL は約1万tokenで1 armあたり1〜2分 |
| GPU時間 | 約 3〜8 時間 | 12 arm × 3回 × 100問の生成を Vulkan で行う。CPU で生成すると約19 t/s なので数日かかる |
| LLM-judge（案aのみ） | 約 3,600 回の採点。概算で数千円規模 | Claude API を使う場合。単価は実行時に確認する。案bなら0円 |
| 人手 | 判断と図の確認で合計1〜2時間 | — |

## 8. 決定事項（2026-11-29 ご主人承認）

| # | 判断 | 決定 |
| --- | --- | --- |
| 1 | ソースモデル | **QAT unquantized** を使う。Q4_0 系が有利に出る点を図に注記する |
| 2 | 日本語タスク評価 | まず案b（無料）で G4 と簡易 G2 を作る。G2 の本番は案a で代表12 arm だけ行う |
| 3 | PPL dev の拡大 | 承認済み。各言語128文書程度の新 dev を作る。train/imatrix/final test と重複しないことを確認する |
| 4 | GPU 実行 | **最優先**。CPU より GPU を優先して速度を取る。Vulkan と HIP（ROCm 7.1 SDK 導入済み）の両方をビルドし、速い方を主経路にする。CPU は比較用に速度だけ測る |
| 5 | imatrix 校正データ | 主: [eaddario/imatrix-calibration](https://huggingface.co/datasets/eaddario/imatrix-calibration)（MIT、ja を含む18言語、fineweb/fineweb-2 由来）。G3 用の比較として、プロジェクトの train 分割と、多言語版と英日版の違いを別 arm にする。使用前に、dev・生成評価との n-gram 重複を検査する |

### 実測（2026-11-29、P1 前半）

- llama.cpp `c9064dde` を HIP と Vulkan の両方でビルドした。出力先は `E:\OpenTernary\tools\llama-c9064dde-{hip,vulkan}`。
- **主経路は Vulkan に決定。** `GGML_VK_VISIBLE_DEVICES=0` で iGPU を除外し、ngl=99 で実行する。
  - Q4_K_M: pp512 6,394 / tg128 231 t/s
  - BF16: pp512 5,277 / tg128 107 t/s
  - 2回実行して PPL が完全一致した
- 量子化 GGUF の PPL は、バックエンドによって最大約1%変わる。Q4_K_M 英語の悪化は、WSL CPU で +0.80%、Vulkan で −0.14%。
  - そのため、すべての arm と BF16 基準を Vulkan で測り直し、既存の CPU 値とは混ぜない。
  - 詳細は `E:\OpenTernary\runs\gemma4-ptq-landscape-001\p1-parity-v3\SUMMARY.ja.md`。
- 1 arm の PPL 採点は約20秒。§7 の CPU/GPU 時間の見積もりは大幅に短くなる（ラダー全体の PPL で1時間未満の見込み）。

### P1 完了（2026-11-29）

- 新 dev「m1-dev-v1」を作った。EN 128区間（32,470 token）、JA 128文書（19,476 token）。
- BF16 の logits（27 GB）を保存した。KL 採点器は自己比較で KL 約5e-9 になった。
- `PREREGISTRATION.json` を固定した。arm・指標・CI・勝ちの判定・停止規則を含む。
- Q4_K_M の基準値:
  - PPL 悪化: EN +2.41%、JA +1.30%
  - KL: EN 0.0404、JA 0.0519（主指標 0.0462）
  - top-1 一致率: EN 90.9%、JA 89.4%
- imatrix の校正データを4種類作った。dev・評価データとの重複を除去済み。
- 発見: `global_data` の train と dev が EN で一部重なっていた。dev は固定し、train 側から重なる文書を除く。
- 詳細は [gemma4-m1-p1-measurement-20261129.ja.md](../research/gemma4-m1-p1-measurement-20261129.ja.md)。

### P2 完了（2026-11-30）

- 比較B のラダーを完了した。50 arm と G3 の 9 arm。
- 詳細は [gemma4-m1-p2-ptq-ladder-20261130.ja.md](../research/gemma4-m1-p2-ptq-ladder-20261130.ja.md)。
- **Q4_0 + imatrix:** KL 0.0032（3.35 GB）で、ほぼ無損失。QAT の効果。
- **それより下は急に崩れる:** IQ3_M 0.30、IQ3_XXS 0.67、IQ2_S 1.51。
- **三値候補の推定サイズ（2.71〜2.79 GB）で超えるべき比較B の線:** IQ3_XXS + imatrix（2.648 GB、KL 0.674）。
- **素朴な TQ1_0 / TQ2_0:** 完全に崩壊する（KL 30）。CPU でも同じ。
- **IQ2_M:** IQ2_S 型テンソルの量子化に異常がある。パレート線の外なので、結論には影響しない。
- **次は P3（比較A）:**
  - imatrix を205投影の分だけに絞る。
  - 205投影だけを差し替えた arm を作る。
  - 投影以外のテンソルが Q4_K_M と byte 単位で一致するか照合する。

### P3・P4 完了（2026-11-30）

- **計画の変更（P3 の前にご主人が承認、`PREREGISTRATION_ADDENDUM_P3P4.json` に固定）:**
  - P3 に A-Q8_0 と A-Q4_0 を追加した。
  - P4 では A-IQ2_M を「A-TQ2_0 の bytes 以下で KL が最良の比較A arm」に差し替えた。
  - P4 の繰り返しは、貪欲デコード1回＋サンプリング3回とした。
  - CPU の速度測定は取りやめた。
- **P3:**
  - 15 arm が有効で、投影以外は全 arm で byte 一致した。IQ2_M と IQ3_M はテンソル単位の型ではないので N/A。
  - 比較A で超えるべき相手:
    - TQ1_0 相当: A-IQ1_S（KL 4.04）
    - TQ2_0 相当: 規則上は A-IQ1_M（3.31）。実質は同じ bytes の A-IQ2_XXS（2.22）
  - 投影以外（Q4_K_M、2.30 GB）だけで KL 約 0.014 が生じる。
- **P4:**
  - 貪欲デコードの正答率は、IQ3_XXS まで BF16 と区別できなかった。
  - サンプリングでは、KL の順に正答率が下がった。
  - KL が2を超える arm は、正答率が有意に低下し、反復や未終了の応答が出た。
- 詳細は [gemma4-m1-p3p4-compA-generation-20261130.ja.md](../research/gemma4-m1-p3p4-compA-generation-20261130.ja.md)。

### P7：QAT の有無で地形図がどう変わるか（2026-11-30 固定、同日 v2 修正）

- **きっかけ:**
  - 固定ソースは Q4_0 向け QAT の重みである。
  - P3 では、imatrix 付きの A-Q4_0（KL 0.0138）が A-Q4_K（0.0423）に勝ち、Q8_0 と並んだ。
  - P2〜P4 の地形のうち、どこまでが QAT の効果なのかを分けて見る。
- **系列（主対象と勝ちの規則は変えない。主線は S1 のまま）:**

  | 系列 | ソース | 中身 |
  |---|---|---|
  | S0 QAT なし | `google/gemma-4-E2B-it@4adf1574` | 通常の BF16 |
  | S1 Q4_0 QAT | 固定ソース（`…-qat-q4_0-unquantized@6befbaca`） | P1〜P4 の結果をそのまま使う |
  | S2 mobile QAT | `google/gemma-4-E2B-it-qat-mobile-transformers@dd693ff4` | 下記 |

- **S2 の中身（transformers の `gemma_quant.py` とファイルのヘッダで確認）:**
  - 重みは、2bit（-2〜1）、4bit（-8〜7）、8bit の整数に、行ごとの float32 スケールを掛ける形。
  - attention と MLP の 0〜14 層は 4bit、MLP の 15〜34 層は 2bit。
  - 埋め込みと出力ヘッドは 2bit で、出力ヘッドは埋め込みと共有しない。
  - 活性化も 8bit に丸める前提の作り。
- **S2 の扱い:**
  - 整数×スケールを float32 で計算して、F32 GGUF に戻す。
  - 戻した値が transformers の逆量子化と完全に一致することを照合する。
  - llama.cpp では重みだけを使う。活性化の丸めと KV の工夫は再現しないので、「mobile ランタイムの品質」とは呼ばない。
  - 変換後に `output.weight` が無ければ止める。黙って埋め込みと共有させない。
- **基準:**
  - 系列ごとに自分の基準（S0 は BF16、S2 は F32 に戻したもの）で full-vocab の参照 logits を取る。P1 と同じ保存・自己比較の停止規則を使う。
  - KL は「その系列を量子化して壊れた量」として見る。
  - 系列をまたぐ比較には、基準の要らない PPL と P4 の正答率を使う。
- **arm:**
  - 型: Q8_0, Q6_K, Q4_K_M, Q4_0, IQ4_XS, IQ3_M, IQ3_XXS, Q2_K, IQ2_M, IQ2_XS, IQ2_XXS, IQ1_M, TQ2_0
  - 比較 B（ファイル全体）のみ。imatrix は系列ごとに自分の基準で作る。データとコマンドは P2 と同じ。
  - noimx は Q8_0, Q4_0, Q4_K_M, Q2_K, TQ2_0 だけ。
  - S2 の基準は、mobile 形式で詰めたときのサイズの位置にも打つ（llama.cpp ではそのサイズでは動かない、と明記する）。
- **生成評価:**
  - 系列ごとに 8 arm（基準, Q4_0, Q4_K_M, IQ3_M, Q2_K, IQ2_M, IQ2_XXS, TQ2_0）。
  - P4 と同じケース、デコード、指標を使う。S1 には Q2_K だけ追加する。
- **図:** 3 系列を重ねた G1-QAT（PPL）、G6-QAT（KL）、G2-QAT（正答率）。
- **結論を言う条件:**
  - 「QAT で Q4_0 が強くなる」と言うには、S1 の Q4_0 の KL が S0 の Q4_0 より低く、95% CI が重ならないこと。
  - 「2bit QAT が llama.cpp の量子化を経ても効く」と言うには、S2 の 2bit arm の KL が、同じ型の S1 より CI ごと低いこと。
- **ディスク:**
  - ピークは約 112 GB の見込み（空きは 146 GB）。
  - 空きが 20 GB を切ったら止めて、消してよいか確認する。消す候補は p4-gen/gguf（約 25 GB、sha 照合で再生成できる）。
- **v2 修正（2026-11-30、承認済み）:**
  - v1 のままでは、S0 の imatrix 付き IQ3_XXS・IQ2_M・IQ2_XS・IQ2_XXS・IQ1_M を llama-quantize が拒否した。
  - 原因は 15〜34 層の `attn_k` / `attn_v` / `attn_k_norm`（60 テンソル）。これらの層は K/V を前の層から借りるので、この重みは使われず、imatrix に値が溜まらない。S1 には最初から入っていない。
  - S0 と S2 の基準 GGUF から、S1 に無いテンソルだけを除く（S2 の `output.weight` は残す）。参照 logits は除く前のものを使い、除いた版がそれを再現すること（PPL が一致し、自己 KL が 1e-6 未満）を確かめてから使う。
  - S0 の v1 の arm と生成は、除いた版で全部測り直す。v1 の記録は置き換え済みとして残し、図と判定には使わない。
- **v3 修正（2026-11-30、承認済み）:** llama-server がモデル出力を Gemma 4 形式として解析できず HTTP 500 を返した問は、空の応答として誤答・異常応答に数える（S0 IQ2_XXS の 1 件だけ）。
- 詳細は `scripts/m1_ptq_landscape/PREREGISTRATION_ADDENDUM_P7.json`（固定済み、`amendments` に v2・v3）。
- **結果:** [gemma4-m1-p7-qat-series-20261130.ja.md](../research/gemma4-m1-p7-qat-series-20261130.ja.md)。「QAT で Q4_0 が強くなる」は成立（S1 0.0032 対 S0 0.380）。2bit QAT は KL 自基準では 4/5 型で成立したが、絶対値（PPL・正答率）では S1 の同じ型より悪い。
