# M1 P1：測定器の固定（Gemma 4 E2B、2026-11-29）

上位計画: [m1-gemma4-ptq-landscape.ja.md](../plans/m1-gemma4-ptq-landscape.ja.md)。

- **run:** `E:\OpenTernary\runs\gemma4-ptq-landscape-001`
- **事前登録:** run 内の `PREREGISTRATION.json`。repo には `scripts/m1_ptq_landscape/` に同じ内容の写しを置いた。
- **final test:** 未開封のまま。

## 結果

すべての数値は Vulkan ビルド（9070 XT のみ、ngl=99）で測った。

| 指標 | EN | JA |
| --- | ---: | ---: |
| 系列数 / 採点 token | 128 / 32,470 | 128 / 19,476 |
| BF16 PPL | 64.882 | 38.302 |
| Q4_K_M PPL | 66.444 | 38.801 |
| Q4_K_M の PPL 悪化（95%CI） | +2.41%（+1.75〜+3.08） | +1.30%（+0.66〜+1.95） |
| Q4_K_M の KL 平均（95%CI） | 0.0404（0.0379〜0.0433） | 0.0519（0.0490〜0.0554） |
| Q4_K_M の KL p99 | 0.301 | 0.387 |
| Q4_K_M の top-1 一致率 | 90.9% | 89.4% |
| BF16 の自己比較 KL（保存誤差） | 4.4e-9 | 5.2e-9 |

- Q4_K_M の主指標 KL（EN と JA の平均）は **0.0462**。以後の三値候補は、この線と、bytes が同じ PTQ と比べる。
- BF16 の保存実行と自己比較実行で、PPL はビット単位で一致した。Q4_K_M は2回実行して、全指標が一致した。
- 95%CI は、文書単位のクラスタ bootstrap（10,000回）で求めた。EN は記事単位（1記事＝2区間）、JA は文書単位。
- EN の PPL が高いのは、wikitext の「` @-@ `」などの表記と、記事を途中で区切った区間が含まれるため。arm 同士の比較には影響しない。

## 作ったもの

1. **新 dev（m1-dev-v1）**
   - 元データは、監査済みの `global_data.json` の dev split のうち、本文型（kind=text）の文書。
   - JA: JSQuAD 本文128文書を全文使用。
   - EN: wikitext 64記事の冒頭から、255 token ずつ2区間を取った。
   - トークナイザが既存の v3 ids と完全に一致することを、作成前に確認した。
2. **KL 採点器 `score_gguf_kl.cpp`**
   - v3 と同じ採点位置で、PPL・全語彙 KL・top-1 を同時に測る。
   - BF16 の logits は uint16 で保存した（EN 17.0 GB、JA 10.2 GB）。1 arm の採点は約1分。
3. **imatrix の校正データ**
   - `eaddario/imatrix-calibration@e87ed55d` から4種類を作った: all / 英日 text / 英日 combined / プロジェクトの train。
   - 32文字の shingle で dev と評価データとの重複を検査し、重なった行を除いた（除いたのは all で1行、英日 text で1行）。
   - 行の順は sha256 で決定的に並べ替えた。どの source でも先頭 800 chunk を使い、token 予算を揃える。

## 分かった問題

`global_data` の train と dev が一部重なっていた。

- EN の dev 128区間のうち37区間が、train と 32文字以上の文字列を共有していた（最大で区間の49.8%）。
- 原因は wikitext の記事内の重複で、以前の監査（冒頭1024文字の minhash と80文字の抜粋照合）では検出できていなかった。
- JA は1区間だけ（2.3%）。
- **対応:** dev は固定したまま、train 側から dev と重なる文書を除く。`imx_train` は 2,000文書のうち1,446文書を使う。
- **M2 への注意:** 学習に train split を使う場合も、同じ除外が必要。
- 詳細は run 内の `p1-dev/DEV_TRAIN_OVERLAP.json`。

## 次

P2（比較Bのラダー）に進む。手順は次のとおり。

1. imx_all から imatrix を作る。
2. 各 arm を量子化し、`score_gguf_kl_vk.exe --ref` で測る。
3. ファイルの hash を記録し、GGUF を削除する。
