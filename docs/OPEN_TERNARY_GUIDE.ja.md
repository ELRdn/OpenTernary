# OpenTernaryを初めて読む人・AIのための現状説明書

**基準日:** 2026-09-30（日本時間）

**照合したGit基準:** `feat/calib-threshold` の `8f47d526a62015089a42f219aaf3cd077037ddfa`。9月26日の全205共同学習用コードと実験データにはGit未追跡物が含まれ、このHEADだけでは実験を再構成できない。
**この文書の目的:** プロジェクトの目的、ソフトウェアの構成、Gemma 4 E2Bの三値化研究で実証できた範囲、未達の条件、根拠の読み方を、事前知識なしで理解できるようにする。

> **28/205候補の追加評価（2026-09-30）:** 旧v4/v5で通過した保存済み28投影候補を再構成し、同じ新devのBOS付き全文で対応HF BF16と比較した。英日PPLは候補29.92/51.50、BF16 26.72/43.80で、悪化は11.98%/17.60%。指示正答は候補31/64、BF16 26/64、collapse 0だが、PPLとcompositeのゲートに不合格。別プロセスでも不合格で、日本語PPLは一致、英語PPLと指示1回答は揺れた。旧v4/v5の通過は旧BOSなし方式の履歴に限る。[新しい一次報告](../runs/gemma4-bos-saved28-20260930-001/FINAL_REPORT.ja.md)を参照。新final_testは開いていない。

> **PPLの測定訂正（2026-09-27）:** 旧HF品質評価は生テキストの文書先頭にBOSを付けていなかった。新devを文書ごとにBOS付き全文で採点し直すと、BF16は英26.72/日43.80、Q4_K_Mは対応GGUF BF16の英26.66/日43.57に対して英26.87/日44.54。全205親hardは英2319.83/日3123.71、R1-U hardは英2256.89/日2288.36で、対応HF BF16より大幅に悪化した。旧表のPPL改善や28/205のv4/v5通過は**旧BOSなし方式での履歴**。9月27日時点では28対象候補と旧v4/v5は新方式で未再評価だった。28対象の後日測定は上記を参照。新しい数値・採点条件・hashは[全文BOS比較](../runs/gemma4-bos-matched-20260927-001/full_document_v3/FINAL_REPORT.ja.md)を参照。封印final_testは開いていない。

> **現在の到達点:** Gemma 4 E2Bの**正準205投影すべて**を三値化し、元のBF16モデルに近い品質で動かす目標は未達である。旧BOSなしv4/v5の固定品質ゲートを通過した最大の保存済み部分候補は**28/205投影**。回転なしCAT-Q型の親pilotに続き、教師生成文脈の比較と共同調整seed43/44を実行し、追加4候補を全205のhard形式で保存した。新devの指示正答は文脈比較の両枝が**5/64**、seed43/44が各**3/64**、対応するBF16は**26/64**。4候補すべて**品質不合格**。runtime再現性と対象重みを読まない再構成は、検査した範囲で成立した。旧Cayley枝は更新1216で停止したまま保全し、新final_testも未開封である。

この文書は時点付きの状態記録である。実装仕様の正本は[README](../README.md)、[CLIガイド](CLI.md)、[研究受入計画](plans/p0-p7-research-acceptance.md)を参照する。最新の研究記録は[9月27日の追加検証](research/gemma4-catq-followup-20260927.md)、親の[回転なしCAT-Q型campaign](research/gemma4-catq-no-rotation-20260926.md)、Git管理外の`runs/`にあるJSON・safetensors。[固定符号付きHadamard実験](research/gemma4-fixed-signed-hadamard-20260925.md)と[旧Cayley campaign](../runs/gemma4-global-t3-20260926-001/FINAL_REPORT.ja.md)は別実験として参照する。後日の結果は出力ファイルと新しい記録を優先する。

## 1. そもそも何を作っているのか

大規模言語モデルは、行列の掛け算に使う大量の数値（**重み**）を持つ。通常のBF16重みは1個あたり16ビットで保存する。OpenTernaryは、その一部または全部を、`-1`、`0`、`+1`の三つの符号と少数のスケール値で表す**三値量子化**を研究するツールキットである。目標は、元モデルの言語能力をできるだけ保ちながら、低ビット表現へ変換できる方法と、それを検証する再現可能な手順を作ること。

「三値」とは、実際の重みが単純に三つの値だけになるという意味ではない。研究で使うG128方式では、同じ行の連続する128個の重みごとにスケールを1個持ち、再構成値は概念的に`符号 × スケール`になる。さらに、現在の研究候補では三値化しない投影や、embedding、正規化層、画像・音声側の重みなども残る。

最初の研究対象は**Gemma 4 E2Bのテキスト経路**である。CLI製品にはTorchAO INT8、Diffusersの一部、GGUFへの限定的な変換などもあるが、これらが動くことと「Gemma 4の三値化が成功した」ことは別の話である。

### 「成功」を混同しないための5段階

| 段階 | 何が分かるか | 現状 |
| --- | --- | --- |
| 数学・コードが動く | `-1/0/+1`への変換、再構成、回転などを実行できる | 実装・検証済み |
| 205対象を処理できる | 正準205投影すべてのhard codeを生成・保存できる | 複数方式で実施済み。回転なし1,024更新候補も独立書き出し2回で一致 |
| 保存物を読み直して推論できる | 独立プロセスで完全性と再構成を確認できる | 回転なし全205でも実施済み。新枝は10更新対5＋5更新の再開同一性も通過。旧Cayley枝の不一致は未解決 |
| 同じ条件のBF16と比べて品質を保つ | 固定した英語・日本語・指示・崩壊ゲートを通る | **205対象では未達**。親pilotと追加4候補が不合格。28対象の研究候補も新BOS付き全文devのPPLとcompositeで不合格。旧BOSなしの開封済みv4/v5では通過した |
| 実用的な三値モデルとして受け入れる | 未開封の最終test、複数seed、全対象、資源計測、実行形式がそろう | 未達。native packed三値推論も未実装 |

したがって、ログに`completed`、`205 modules`、`file_integrity`、`accepted: true`のどれか一つがあっても、その一語だけで最終成功とは判断しない。**何を検証した`accepted`なのか**と、対象数・データ分割・実行形式を必ず読む。

## 2. 対象モデルと「205」の意味

固定した研究ソースは`google/gemma-4-E2B-it-qat-q4_0-unquantized`のrevision `6befbaca7398925921802abd1f277b495b78b738`。このマシンで使用したローカルBF16ソースは`D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized`である。名前のとおり**QAT系のunquantizedスナップショット**であり、別のGemma 4 E2B配布版へ結果を一般化しない。「BF16との比較」は常にこの固定ソースとの比較を指す。

比較対象は全パラメータではない。Gemmaアダプタのポリシーで選んだ**テキスト側Linear投影205個**である。`q/k/v/o_proj`はattention、`gate/up/down_proj`はMLPの行列である。35層のうち層0〜14は各7個、層15〜34は各5個で、`15×7 + 20×5 = 205`。役割別には`q/o/gate/up/down`が各35個、`k/v`が各15個。対象名の正本は`runs/gemma4-all205-rotation-200steps-manifest-20260925.json`の`rotations`キーと、[対象集合の監査](TARGET_MODULE_SET_REPORT.md)で確認できる。

以前は`per_layer`系列71個が混入し、276対象として扱う誤りがあった。現在の正準集合はそれらを除外する。embedding、LM head、norm、PLE/per-layer、vision、audioなども高精度ポリシーまたは対象外として扱う。**205個すべてが三値になっても「モデルの全パラメータが三値」とは言えない。** この205投影は、モデル全パラメータ数の約35.9605%に当たるという研究記録がある。現在の「28/205」はモジュール**個数**の比率であり、モデル全体の容量削減率ではない。

## 3. 三値化と回転を、式から理解する

### 3.1 基本のG128 AbsMean

各Linear重み行を最後の次元に沿って128個ずつ区切る。各グループ`g`について、FP32で`scale_g = mean(abs(g))`を計算する。`scale_g`がゼロなら符号は全部ゼロ。それ以外は`code_i = clamp(round(weight_i / scale_g), -1, 1)`とし、推論用の再構成値を`code_i × scale_g`とする。現行の丸めはPyTorchのties-to-evenである。実装は[`src/openternary/quant/grouping.py`](../src/openternary/quant/grouping.py)、単純なグループなし版は[`ternary.py`](../src/openternary/quant/ternary.py)。

**例:** 4個の重みが`[0.2, -0.1, 0.0, 0.3]`なら平均絶対値は`0.15`。各値をスケールで割って丸め、符号を`{-1,0,+1}`へ制限する。実際の研究では4個ではなく128個単位でこれを行う。元の小数を完全復元できるわけではなく、丸め誤差が出る。その誤差が層を通して蓄積すると、文の生成能力が崩れうる。

### 3.2 なぜ重みを回転するのか

三値化前に、重みの特徴軸を直交変換で混ぜる。固定符号付きHadamard実験では、モジュール名とseed 42から決めた符号対角行列`S`と、正規化Hadamard行列`H`を使い、行ベクトル表記で`R = S H`とする。重み`W`は`W R`、そのLinearに入る活性化`x`は`x R`に変える。`R Rᵀ = I`なので、三値化**前**なら`(x R)(W R)ᵀ = x Wᵀ`で同じ関数になる。重みだけ回して入力を回さなければ、元のモデルとは違う関数になる。

固定実験の最大Hadamard幅は1024。Gemma 4に多い入力幅1536は1024で割り切れないため、実装は**H1024とH512の二つ**に分ける。幅は重み行の最後の次元によって変わる。実装は[`src/openternary/quant/rotation.py`](../src/openternary/quant/rotation.py)。この変換はBonsai 2の発想を参考にした**OpenTernary独自のGemma実験**であり、Bonsai 2の学習手順や成果を再現したという主張ではない。

もう一系統の実験では、128×128の学習可能なCayley直交回転を使用した。CLIの`quantize --rotation-manifest`は、この**学習済み回転plan**に対応する。一方、現在の28対象を構成する固定符号付きH1024の追加と複数artifactの合成は、主に専用の研究スクリプトで行った。`openternary quantize`へ28対象候補をそのまま一つの公開オプションで渡せる、と解釈しない。

### 3.3 hard code、fake quant、packedの違い

- **hard code:** `-1/0/+1`が確定済みの符号。学習中の連続値や「あとで丸める予定」という状態ではない。
- **fake quant:** 符号とスケールからBF16などの浮動小数点重みを再構成し、通常の行列演算で推論する。品質やアルゴリズムの研究には使えるが、三値専用カーネルの速度を示さない。
- **packed:** 3符号を固定幅2ビットで収納する保存形式。CLIにはpackingと整合性検証があるが、**native packed三値演算カーネルはない**。回転を要する研究モデルの`ternary-packed` exportは対応する入力変換runtimeがないため拒否される。

固定H1024研究artifactのsafetensorsには、対象ごとの`.codes`（int8）、`.scales`（FP32）、`.weight`（再構成BF16）が入る。`.weight`を持つ研究ファイルの容量やVRAMを「完成した2ビット配布モデルのサイズ」と読み替えない。

## 4. ソフトウェアはどのような構成か

```mermaid
flowchart TD
  U[利用者 / Python API] --> C[cli: 引数・JSON・終了コード]
  C --> S[services: 計画・変換・保存・評価・探索]
  S --> A[adapters: Gemma等の対象分類と読込]
  S --> B[backends: Ternary / TorchAO]
  B --> Q[quant: 三値符号・G128・回転・packing]
  S --> E[experiment / artifacts: run・manifest・hash]
  E --> V[benchmark: PPL・指示・資源計測・比較]
  R[研究スクリプト] --> A
  R --> Q
  R --> V
  R --> X[runs: JSON・ログ・safetensors]
```

| 場所 | 実際の責務 | 初めて読むときの入口 |
| --- | --- | --- |
| `src/openternary/cli/` | `inspect`、`plan`、`quantize`、`calibrate`、`benchmark`、`quality`、`compare`、`export`、`optimize`などの入口 | [`cli/main.py`](../src/openternary/cli/main.py)、[CLIガイド](CLI.md) |
| `src/openternary/services/` | CLIとPython APIから共通利用する変換、artifact検査、評価、探索 | [`services/execution.py`](../src/openternary/services/execution.py)、[`services/artifacts.py`](../src/openternary/services/artifacts.py) |
| `src/openternary/adapters/` | モデル/部品の識別、対象投影の分類、モデル読込 | [`adapters/gemma4.py`](../src/openternary/adapters/gemma4.py)、[`adapters/base.py`](../src/openternary/adapters/base.py) |
| `src/openternary/backends/` | TernaryとTorchAOなどの方式選択 | [`backends/ternary.py`](../src/openternary/backends/ternary.py) |
| `src/openternary/quant/` | 三値化、G128、回転、packing、誤差指標 | [`quant/grouping.py`](../src/openternary/quant/grouping.py)、[`quant/rotation.py`](../src/openternary/quant/rotation.py) |
| `src/openternary/calibration/` | 活性化収集、損失、最適化、checkpoint再開 | [`calibration/runner.py`](../src/openternary/calibration/runner.py) |
| `src/openternary/benchmark/` | 固定データによる品質・速度・資源測定と品質ゲート | [`benchmark/quality_runner.py`](../src/openternary/benchmark/quality_runner.py)、[`benchmark/acceptance.py`](../src/openternary/benchmark/acceptance.py) |
| `src/openternary/research/global_ternary/`、`scripts/` | 正式CLIとは別の全205共同学習、教師cache、hard保存、別プロセス評価と診断 | `train_gemma4_global_ternary.py`、`evaluate_gemma4_global_bundle.py`。9月26日時点でGit未追跡 |
| `tests/` | 数学、adapter、CLI、artifact、品質契約などの自動テスト | 対応機能名の`test_*.py` |

通常のCLIは**モデルを調べる → 対象と設定を計画する → 変換・保存する → 読み直して測る → BF16と比較する**という流れ。CLI-0〜8の製品実装と人工fixture/実モデルでの検証は[実装・検証表](CLI_IMPLEMENTATION_STATUS.md)に記録済み。2026-09-25に確認したGitHub CIでは、基準commit `35570322`のworkflowも[成功](https://github.com/ELRdn/OpenTernary/actions/runs/36134532385)している。これは**ソフトウェアの自動検査が通った**という証拠であり、205対象のモデル品質合格を意味しない。

CLIの`export`は`safetensors`、`ternary-packed`、TorchAO固有形式、限定的GGUF bridgeを提供する。ただしGGUFの実行確認は人工LlamaのCPU側など条件付きで、現在のGemma 4固定H1024研究モデルをそのまま普通のGGUF実行環境で動かせるわけではない。TorchAO INT8が一つの固定validationで合格した記録も、三値化の成功やnative INT8行列カーネルの証明ではない。

## 5. 品質をどう判定しているか

研究では、英語一般文の**PPL**（perplexity）、日本語文のPPL、64件の指示ケースの**exact match**正答率、異常反復などの**collapse件数**を使う。PPLは低いほどよく、指示正答率は高いほどよい。PPLだけ良くても、質問への答えが悪化すれば不合格になる。

これは研究用に固定した**限定的な品質ゲート**である。通過しても、長文対話、コーディング、画像・音声、日本語の自然さ、一般的な知能の維持をまとめて証明するわけではない。逆に、このゲートに落ちた候補を総合PPLだけで救済することもしない。

候補`c`と、**同じソース・トークナイザ・データ・split・dtype・推論実装・評価条件**のBF16対照`b`を比べる。固定した判定式は次のとおり（実装は[`benchmark/acceptance.py`](../src/openternary/benchmark/acceptance.py)）。

```text
英語変化率 = (候補の英語PPL - BF16の英語PPL) / BF16の英語PPL
日本語変化率 = (候補の日本語PPL - BF16の日本語PPL) / BF16の日本語PPL
指示差 = 候補正答率 - BF16正答率  （単位: パーセントポイント）
総合 = 0.35 × (-英語変化率) + 0.35 × (-日本語変化率)
     + 0.30 × (指示差 / 100)
```

**同時に**、総合が正、英語PPL悪化が2%以下、日本語PPL悪化が2%以下、指示正答率の悪化が2ポイント以下、collapseがゼロでなければならない。source/interface・データ・プロトコルのfingerprintも照合する。64問では1問の差が**1.5625ポイント**、2問差は**3.125ポイント**。2問差を丸めて合格にしない。

v4、v5の品質JSONは各々calibration 32、validation 128、test 128の本文レコードと、validation/test各64件の指示ケースを持つ。ファイルは`data/quality/gemma4-e2b-quality-v4.json`と`...-v5.json`。**v4/v5は実験で既に結果を見て候補選択に使ったため、今後の最終候補の「未開封test」には使えない。** 新しい独立した最終testが必要で、校正データと重複させてはならない。既存データや閾値を都合よく変更して合格扱いにすることもできない。

固定H1024研究の現在の比較はRX 9070 XT上のBF16・**eager attention**をそろえたもの。研究runnerの`quality-runner-v1` fingerprint自体にはattention実装が符号化されていないため、fingerprint一致だけで「同条件」とは断定できない。BF16レポートの`research_execution.text_attention_implementation`と候補の`attention_implementation`がともに`eager`であることも確認する。

この比較の記録済み生成条件はseed 42、PPL文脈長128 token・stride 64、`thinking=false`、`do_sample=false`、`num_beams=1`、`max_new_tokens=64`、要求・実行dtype BF16、実device `cuda:0`。この設定を変えた測定値を同じ表へ混ぜない。

現在のeager対照と28対象候補で一致した識別子は次のとおり。これらは**同条件の証拠**であって、品質合格の代わりではない。

| 分割 | データfingerprint | quality protocol fingerprint |
| --- | --- | --- |
| v4 validation | `2edfc7751dde834173d4610ce603a890c705827d1c8926728c83f6446dbcb996` | `fa5032cbd7552f200672e771d43510be0cb30f8e4376fc0ecdffbe3c2a05ffc0` |
| v5 test | `d58586592aa54c165c94e63c952d97f82be129c92ae4a73495d2671145064d5f` | `186c62b61cd1ff21a7729d1c9a114c2a4a9e5344c4a06a5120a8aaeec2c292af` |

## 6. 実験の経緯と、2026-09-27時点の結果

| 系統 | できたこと | 品質についての結論 |
| --- | --- | --- |
| 単純なG128・校正方式 | 正準205対象を変換・保存・再読込できる。CLIのpacked往復検証もある | 205対象の品質ゲートは不合格 |
| 学習済み128次元回転 | 35個の`q_proj`候補が古いv2/v3で通過。別のv4で不合格。200-step版はv4を通過したがv5で不合格 | 局所損失の改善は全モデル品質の保証にならない |
| 全205の学習済み回転・blockwise研究 | hard codeやcheckpointを保存・検証できる | 全体の品質崩壊。保存・再読込済み205候補のv4指示正答率は0%、collapse 64/64という記録がある |
| 固定符号付きH1024を205対象へ一括適用 | 入力側にも対応回転をかけたin-memory screenを実行 | v4で英語/日本語PPL 7261.130/22939.740、指示0%、collapse 1/64。**不合格**。この方式の205対象snapshotは保存していない |
| 28対象の混合幾何候補 | hard G128をGPUで保存し、独立プロセスで複数artifactを照合・再読込 | 旧BOSなしのeager BF16対照に対してv4とv5で通過。ただし28対象のみで、v4/v5は開封済み。後日のBOS付き全文new-devではPPLとcompositeが不合格 |
| 層7追加の31対象候補 | `q/k/up`をGPU保存して再読込。別の`q/k/v`も画面上で試験 | 前者はv5指示ゲートで2回不合格。後者はv5英語PPLで不合格 |
| 全205の共同学習campaign（9月26日） | 固定Cayley回転、G128 AbsMean、全モデル損失でscale-onlyとrank 8を短期学習。205件のhard符号・FP32 scale・回転をそれぞれ保存し、別プロセスで新dev評価 | 両候補とも不合格。長いrank 8 pilotは再開同一性が成立せず更新1216で停止。final_testは未開封 |

### 6.1 「28対象」の中身

28対象は一つの同質なH1024モデルではない。層0の7投影は混合校正で作った保存済みhard block、層1の`q_proj`は128次元Cayley回転の**ほぼ初期状態のstep 0**から作った保存済みhard符号である。残り20投影は固定符号付きH1024で追加した。層別の選択は次のとおり。

| 層 | 三値化した投影 | 個数 |
| --- | --- | ---: |
| 0 | `q, k, v, o, gate, up, down` | 7 |
| 1 | `q`（学習回転系）、`k, v, o, gate, up`（固定H1024） | 6 |
| 2 | `o, up` | 2 |
| 3 | `o, down` | 2 |
| 4 | `q, k, o, up` | 4 |
| 5 | `q, k, down` | 3 |
| 6 | `q, k, v, up` | 4 |
| **合計** | **7 + 6 + 2 + 2 + 4 + 3 + 4** | **28** |

保存元は`runs/gemma4-blockwise-mixed-20260925/layer0.safetensors`、`runs/gemma4-global-rotation-q1-early1-20260925.safetensors`、各層の`runs/gemma4-fixed-h1024-*-hard-gpu-20260925.safetensors`である。レポートには対象名、元ソース同一性、manifest hash、符号・スケール・再構成の検査、artifact SHA-256を記録する。**28対象を合成した単一の配布用snapshotやpacked runtimeが完成したわけではない。** 研究評価スクリプトが各保存物を読み、BF16モデルの該当Linearへ再構成重みと入力回転hookを適用する。

### 6.2 同じ環境のBF16との品質比較

以下は**旧BOSなしPPL方式**で**eager attention**をそろえた履歴上の比較。すべて64件の指示ケースでcollapse 0。値はレポートを小数第3位へ丸めたもの。

| 分割 | BF16: 英語/日本語PPL・指示 | 保存済み28対象: 英語/日本語PPL・指示 | 固定ゲート |
| --- | --- | --- | --- |
| v4 validation | 1351.609 / 1722.587・57.8125% | 1219.284 / 1366.518・60.9375% | PASS |
| v5 test | 1272.395 / 1427.770・59.3750% | 初回1137.889 / 1144.809・60.9375% | PASS |
| v5 test、別プロセスの後続2回 | 同じBF16対照 | 1138.880 / 1147.549・59.3750% | 2回ともPASS |

保存済み28対象のv4再実行は集計値と64回答hashが一致。v5初回と後続2回では**64回答中2件が変化**し、後続2回同士は一致した。全回ゲートを通ったが、完全に決定論的な推論とは言えない。また、v5を候補選択にも使ったため、これは最終的な未知データ汎化の証明ではない。主要な根拠は`runs/gemma4-twentyeight-h1024-layer6-q-k-v-up-saved-eager-v{4,5}-20260925.json`と対応する`.quality.json`、`-repeat`、`-repeat2`である。

### 6.3 なぜ31対象を採用しなかったか

28対象の上に層7の7投影を一括追加するとv4指示正答率40.625%で不合格。単独では`q/k/v/up`がv4通過したが、この4つを同時に加えると54.6875%で不合格。`q/k/up`の3つに絞った保存済み31対象候補はv4を通ったが、v5では**56.25%対BF16 59.375%**で2回同じ指示ゲート不合格だった。`q/k/v`はv4を通ったが、v5英語PPLが1350.157となりBF16の1272.395から**6.11%悪化**して2%上限を超えた。個別合格やv4合格を、組み合わせ全体・別分割の合格とみなせない。[層7の詳しい表](research/gemma4-fixed-signed-hadamard-20260925.md#layer-7-screening-and-rejected-31-target-pilots)を参照。

### 6.4 全205共同学習campaignの新devと停止条件

9月26日のcampaignは、固定した205件の学習済みCayley回転を使い、重みの小数部分とrank 8の低ランク補正をroundの内側で学習する方式を試した。温度2の教師top-64＋tail KLとnext-token CE（係数0.1）を全モデル損失に使う。固定ソース、回転manifest、データ、教師cacheの同一性と資源上限を記録した。新trainは2,000文書、新devは320文書で、v1～v5等とのID・本文・近似重複を監査した。近似監査は言い換え等の完全な排除を証明するものではない。教師cacheはtrain 2,028、dev 328 shardを保存した。新final_testは**access_count 0、封印中**である。

以下は旧BOSなし方式の新dev、BF16/eager、英日PPL最大128 token・stride 64、64問の指示評価をそろえた履歴上の測定値。v4/v5の表やBOS付き全文方式と数値を直接比較しない。

| 指標 | BF16 | scale-only・2更新 | rank 8・8更新 |
| --- | ---: | ---: | ---: |
| 英語PPL | 949.5917 | 3216.5582 | 3213.2230 |
| 日本語PPL | 1769.8869 | 1629607.9970 | 1612373.6950 |
| 指示正答率 | 40.625% | 0% | 0% |
| collapse | 0/64 | 63/64 | 63/64 |
| composite | — | -322.8669 | -319.4575 |
| 固定ゲート | 対照 | **FAIL** | **FAIL** |

これらは205件のhard code・FP32 scale・回転だけを保存し、別プロセスで再構成した**短期候補**の結果である。rank 8の8更新がscale-onlyよりPPLをわずかに改善しても、品質合格には遠い。長いrank 8 pilotは**更新1216・191,498 non-pad token**でcheckpoint停止し、`lambda≈0.73`、hard-only更新0回。このcheckpointをhard候補として評価していない。rank 16と学習seed 43/44も未実施。

停止理由は`BLOCKED_RUNTIME_EQUIVALENCE`。更新1089～1128の再計算ではデータID・cursor・token数・`lambda`が一致したが、KL最大差0.1003、CE最大差0.1212、勾配norm最大差0.2763だった。固定した回転後重み・初期符号・scaleは全205件で別プロセス一致し、BF16の勾配付きforwardも一致する。最初の差はlayer 0の`q_proj`出力。切り出したFP32回転をFP64にすると局所演算は安定したが、**全モデルの別プロセス1更新はなお2種類の結果**になった。FP64方式を解決策として採用したわけではない。詳細は[数値同一性監査](../runs/gemma4-global-t3-20260926-001/runtime_equivalence_audit.json)。通常の全モデルforward・backward・1更新が固定recipeで再現するまでpilotを再開せず、候補選択もfinal_test開封も行わない。

後続の読取専用診断では、同一checkpoint・入力・optimizer・RNGから元recipeを2別プロセスで再生し、layer 0 `q_proj`のFP32固定重み回転と入力回転が最初に異なると特定した。hard再構成重みとscaleは一致したが、BF16実効重み297要素、`q_proj`出力426要素が異なった。先の「全205回転基底一致」は独立したbasis probeの結果であり、全モデルtrain経路で毎回一致する意味ではなかった。FP64回転診断の5回はforwardが一致した一方、うち1回で勾配と更新後パラメータが異なった。**再開同一性ゲートは引き続き不合格**。詳細は[診断報告](../runs/gemma4-global-t3-diagnosis-20260926-001/DIAGNOSIS_REPORT.ja.md)。

### 6.5 回転なしCAT-Q型campaignと再起動後の復旧

別実験ID `gemma4-catq-no-rotation-20260926-001` で実行。CAT-Qの公開式・保存契約を参考にしたGemma用の独自実装であり、未公開の公式trainerを再現したとは呼ばない。中心・scale・閾値と量子化内の低ランク補正で符号を決めるが、最終重みは**FP32 scale × hard三値符号**だけで再構成する。中心、A/B、BF16残差を推論へ残さない。

最初の4層28投影についてA（AbsMean/rank 8）、B（CAT-Q型/rank 8）、C（同rank 64）を各8更新・1,242 tokenで比較。Bを主仮説として18の重複windowへ展開し、全205をhard保存した。Bを最良の局所MSE枝と主張するものではない。その後、全モデルのKL＋0.1 CEで中心・scale・閾値を共同調整した。共同調整中のA/Bは凍結している。

| 新dev・保存物の独立評価 | 英語PPL | 日本語PPL | 指示 | collapse / 64 |
|---|---:|---:|---:|---:|
| 対応するBF16 | 949.59 | 1,769.89 | 40.625% | 0 |
| 全window終了 | 142,256.42 | 43,716,522.26 | 0% | 60 |
| top-64＋tail KL・8更新 | 32,161.64 | 889,406.84 | 0% | 45 |
| full KL・8更新 | 24,603.49 | 356,589.93 | 0% | 37 |
| full KL・128更新 | 2,927.49 | 5,053.78 | 0% | 33 |
| full KL・1,024更新・fresh 1 | 854.84 | 1,296.31 | 4.6875% | 1 |
| full KL・1,024更新・fresh 2 | 854.84 | 1,296.31 | 4.6875% | 1 |

全候補が固定品質ゲート不合格。128更新版が継続条件を満たしたため、事前登録した上限1,024更新まで実行して終了した。最終候補の英語PPLはBF16比で約9.98%、日本語は約26.76%低く、compositeは+0.020762449。ただし指示正答はBF16の26/64問から3/64問へ減り、35.9375ポイント低下した。collapseもゼロ条件を満たさないため、`FAIL_QUALITY`である。

最終bundleの独立書き出し2回はmanifest hashが一致し、別プロセスのdev評価2回でもPPL、64問すべての回答token列、対象外783 parameter tensor（約32.69億要素）のhashが一致した。pilotの164,325 tokenは全てhard-onlyで、2,028校正系列のうち1,024系列を処理した量である。全データ1周や収束を確認したものではない。稼働artifactは約80.49 GiB、pilot経過時間は2.429時間だった。[最終報告書](../runs/gemma4-catq-no-rotation-20260926-001/FINAL_REPORT.ja.md)と[再読込検査](../runs/gemma4-catq-no-rotation-20260926-001/FRESH_RELOAD_REPORT.json)に記録した。

通常のGPU低ランク積で勾配が不一致になったため、固定順序の外積和を新recipeに採用した。full KLの連続10更新と5更新＋保存終了＋別プロセス5更新は、logits・損失・全勾配・更新後hashが一致。BF16 PPLの採点も固定train英日2例で独立FP64参照と照合し、平均NLL最大差5.45e-7、各非初期tokenの採点が1回ずつであることを確認した。一般文のtop-64質量は約15〜17%で、full KLとの大きな差を測ったうえで新しい損失枝を追加している。

PC異常終了時は8更新後の学習変数が保存済みで、66/205件で止まったhard書き出しを復旧した。既存66件の符号・scaleは完全一致。異常終了の原因は未特定。以後は物理VRAM80%のallocator上限、checkpointing、8更新ごとの保存、別プロセスの1投影ずつのexportを採用し、学習peak約9.32 GB、export peak約0.515 GBを測定した。詳細と証拠は[研究記録](research/gemma4-catq-no-rotation-20260926.md)を参照。

### 6.6 指示書に対する追加検証（9月27日）

新run `gemma4-catq-followup-20260926-001` で、未実施だった数学境界テスト、optimizer状態監査、学習再開、対象BF16重みを読まない再構成、共有K/V、教師自己生成文脈、追加の共同調整seed、旧v4/v5回帰を検証した。[指示書の達成状況](../runs/gemma4-catq-followup-20260926-001/COMPLETION_MATRIX.ja.md)は実装・実行・品質・最終受入を分けて記録する。

|新devの候補|英語PPL|日本語PPL|指示正答|collapse / 64|固定判定|
|---|---:|---:|---:|---:|---|
|対応するBF16・追加再測定|949.591745|1769.886862|26/64（40.625%）|0|参照|
|通常文脈・追加178更新|914.929641|1123.057783|5/64（7.8125%）|1|FAIL_QUALITY|
|BF16生成文脈・追加185更新|1338.845130|2043.305858|5/64（7.8125%）|0|FAIL_QUALITY|
|共同調整seed43・1,024更新|906.083581|1339.045038|3/64（4.6875%）|0|FAIL_QUALITY|
|共同調整seed44・1,024更新|1027.241225|1304.228194|3/64（4.6875%）|1|FAIL_QUALITY|

文脈比較は同じ32のtrain親から、英日×一般文/QAを各8親、各6,144入力token、合計24,576 tokenずつ使った。教師の生成は774 token、EOS率68.75%。実際に出たEOSを保持し、回答は挙動を学ぶ対象とした。損失対象tokenは通常文脈4,803、生成文脈4,013で、更新数も異なる。生成文脈はcollapseを減らしたが、指示の正答数は対照と同じでPPLは悪化した。

seed43/44は親pilotと同じ全window終了状態から、それぞれ164,325 hard入力tokenを学習した。中心・scale・thresholdを更新し、A/Bは凍結。親seed42はcache順、43/44は同じ先頭1,024系列を並べ替えた。**全工程を別々に初期化した3seedの受入ではない。** 1,011種類のrow IDに対して1,024種類の実token列があることも監査した。

数学の関連26テストが通過。新runnerの連続10更新対別プロセス5＋5は、615学習tensorの勾配・更新状態とlogits・lossが完全一致した。親候補の再構成では元205対象tensor読取0、学習状態読取0でlogitsと対象外hashが一致した。checkpointの電源断障害注入は未実施。通常の保存・再開の一致を、あらゆる異常終了からの復旧保証とは扱わない。

親1,024更新候補の旧v4/v5回帰は両方不合格だった。指示はv4で6/64対BF16 37/64、v5で4/64対38/64。両splitでPPLは改善しcollapse=0だが、指示とcompositeの条件を満たさなかった。共有K/Vと独立再評価の詳細は[追加検証記録](research/gemma4-catq-followup-20260927.md)にまとめる。

追加4候補は各2回の独立評価でPPL集計と64回答token列が完全一致した。共有K/VのA/B/Cは12〜15層・16〜19層の計6枝を完了。外部producerのBがVRAM上限で止まったため、8更新の一致を確認したCPU中間値退避をB/Cへ適用した。rank64の優位性は確認できなかった。今回の実行は389,826 token、親実験との稼働artifactは約94.940 GiBで終了した。[最終報告](../runs/gemma4-catq-followup-20260926-001/FINAL_REPORT.ja.md)に成功・失敗・未達を分けて記録している。

## 7. 速度・容量について、今言えること

同じRX 9070 XTで得たv5 quality runnerの推論時間は、BF16の2回が**82.703秒・52.834秒**、保存済み28対象の3回が**73.951秒・70.510秒・97.589秒**だった。実行間のばらつきが大きく、この数値から安定した速度比や高速化を結論できない。両者のPyTorch allocatorによるピークVRAMも約9.99 GiBで近い。28対象の研究runtimeはBF16重みへ再構成し、FP32回転をPython hookで実行するため、packed三値の速度・省VRAMを測っていない。

全205固定H1024をin-memoryで試した際には、同じrunnerの推論時間が候補1558.566秒、BF16 61.282秒という観測もある。これは**そのPython研究実装が遅かった**ことを示す。候補は品質不合格で出力長も異なり、三値方式一般や将来の専用カーネルが25倍遅いという意味ではない。容量を評価するときも、理論的な2ビット符号量、scaleの追加量、対象外BF16、研究artifactの再構成BF16、実際のファイル総量を分けて数える。

## 8. 現在の作業環境と記録の所在

| 項目 | 2026-09-27の確認結果 |
| --- | --- |
| Git | `D:\VibeCoding\OpenTernary`、branch `feat/calib-threshold`、HEAD `8f47d526`。9月25日の`35570322`で確認したCI成功を、現HEADや未追跡の共同学習コードのCI成功と取り違えない。今回remote parityは未確認 |
| GPU/実行環境 | Windows、AMD Radeon RX 9070 XT、Python 3.12、`torch 2.13.0+rocm10.0.0`、`transformers 5.17.0`。研究時は`.venv-rocm\Scripts\python.exe`を明示して使用 |
| BF16ソース | 上記の固定Gemma QAT-unquantized revision。source fingerprintは`54e2ebe9f8fa773600f4b7fa1b96c023f1bb90cfcf4b977e69da0b5542924402`、tokenizer等のinterface fingerprintは`3d6026effd6655743f78d95cb9195073e622b64fe8572d734006abbf6479b664` |
| 回転対象manifest | `runs/gemma4-all205-rotation-200steps-manifest-20260925.json`。SHA-256は`6bbcb65083ce84de6593a36536b64d01d5a66a799991cdb762f75664965954af` |
| 実験成果物 | `runs/`は`E:\OpenTernary\runs`へのWindows junctionで、Git管理外。別PCのcloneには自動では現れない |
| 最新campaign | `runs/gemma4-catq-followup-20260926-001/`。文脈比較2枝と共同調整seed43/44を学習・hard保存・独立評価各2回まで実行済み。4候補とも`FAIL_QUALITY`。共有K/Vは6枝を完了。親実験は`gemma4-catq-no-rotation-20260926-001` |
| 旧Cayley campaign | `runs/gemma4-global-t3-20260926-001/`。更新1216、`BLOCKED_RUNTIME_EQUIVALENCE`で保全。新枝の実測と混同しない |
| 品質データ | `data/quality/`はGit管理外。データ本文、split、fingerprintの一致を確認してから比較する |
| 自動継続とGPUジョブ | 毎時automationは`PAUSED`を再確認。追加検証の全workerは終了。ユーザー希望に従いOllama併用を維持。旧Cayley停止markerとfinal_test封印状態のhashは不変 |
| Git未追跡物 | `.hf_datasets/`、`.venv-rocm/`、`data/`、9月26日の研究package・研究コード・テストが残る。掃除・Git追加・上書きをしない |
| 公開可否 | `pyproject.toml`のproject licenseは`TBD`。公開releaseの権利者判断は未完了 |

主な参照先は[README](../README.md)、[研究ロードマップ](../ROADMAP.md)、[CLIロードマップ](../CLI_ROADMAP.md)、[CLI実装状況](CLI_IMPLEMENTATION_STATUS.md)、[P0〜P7受入計画](plans/p0-p7-research-acceptance.md)、[固定符号付きHadamard研究](research/gemma4-fixed-signed-hadamard-20260925.md)、[全205共同学習の中間報告](../runs/gemma4-global-t3-20260926-001/FINAL_REPORT.ja.md)。古い[`docs/README.md`](README.md)や旧Phase文書は歴史的設計・当時の進捗を含むため、日付を確認せず現在の到達点として引用しない。

## 9. 初めて引き継ぐ人・AIの読み取り手順

最初に**読み取りだけ**で次を確認する。PowerShellの例はこのマシンのパスであり、他の環境では置き換える。

```powershell
Set-Location 'D:\VibeCoding\OpenTernary'
git status --short --branch
git log -1 --oneline
Get-Item runs | Select-Object FullName,LinkType,Target
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'OpenTernary|gemma4' } |
  Select-Object ProcessId,CommandLine

$report = Get-Content 'runs/gemma4-twentyeight-h1024-layer6-q-k-v-up-saved-eager-v5-20260925.json' -Raw | ConvertFrom-Json
$report | Select-Object ternary_module_count,attention_implementation,candidate_summary,quality_gate
$catqQualityReport = Get-Content 'runs/gemma4-catq-no-rotation-20260926-001/pilot1024_new_dev_fresh_1.json' -Raw | ConvertFrom-Json
$catqQualityReport | Select-Object status,installed_targets,quality_gate
$catqQualityReport.quality.summary
Get-Content 'runs/gemma4-catq-no-rotation-20260926-001/FRESH_RELOAD_REPORT.json' -Raw
Get-Content 'runs/gemma4-catq-followup-20260926-001/COMPLETION_MATRIX.ja.md' -Raw
Get-Content 'runs/gemma4-catq-followup-20260926-001/STATUS.ja.md' -Raw
$campaign = Get-Content 'runs/gemma4-global-t3-20260926-001/runtime_equivalence_audit.json' -Raw | ConvertFrom-Json
$campaign | Select-Object status,checkpoint_update,checkpoint_nonpad_tokens,final_test_status
Get-FileHash 'runs/gemma4-fixed-h1024-layer6-q-k-v-up-hard-gpu-20260925.safetensors' -Algorithm SHA256
```

最後の層6artifactの期待SHA-256は`004feb4640076a02531ba4783804a48badccba1596e88ab9ebb35bff347ec328`。JSONレポートの`accepted: true`だけを見るのではなく、`ternary_module_count`、`in_memory_fixed_modules`が空か、artifact hash、BF16 control、data/protocol fingerprint、attention実装、元ソースの一致をたどる。`runs`がないcloneなら「成果物は未配置」と記録し、架空の再現結果を作らない。

**研究を再開する際の順序:** 稼働プロセスと既存出力を確認する → 固定BF16ソース・205対象・split・品質ゲート・上限を確認する → 使用するrecipeの全モデルforward・backward・1更新・中断再開の検査を確認する → validation側の事前登録した実験を実行する → hard符号を保存する → 別プロセスで読み直して同条件のBF16と比較する。新しい回転なし枝のruntimeは通過したが、旧Cayleyの停止markerは保全する。final_testはdev合格・候補とrecipeの凍結・明示的な最終評価許可がそろってから一度開く。毎時automationはPAUSEDを維持する。

変更や実験を行う場合は[`AGENTS.md`](../AGENTS.md)と[`docs/AGENTS.md`](AGENTS.md)の作業規約も読む。元BF16重み、既存`runs`、データ、仮想環境、Git未追跡物を保持する。同じGPUジョブを二重起動しない。研究の品質閾値を緩めたり、v4/v5を未開封testと呼んだり、28対象の結果を205対象へ外挿したりしない。

## 10. 未解決の課題と、次に必要な証拠

1. **実行再現性:** 回転なし枝の10更新対5＋5更新と親保存物の独立評価は一致。追加seed43/44も同じwindow初期値から実行したが、全工程を独立初期化した複数seedは未実施。recipe変更時には再検査する。旧Cayley枝の不一致と電源断障害注入は未解決・未検証である。
2. **205対象の品質:** hard符号を保存・再読込した全205候補が固定ゲートを通ること。教師自己生成文脈の比較は実行したが、両枝とも5/64正答で不合格。共同調整seed43/44も各3/64で不合格。別配合の最適化や長期収束を、この短期比較だけから結論しない。
3. **独立した最終評価:** v4/v5は開封済み。新final_testは封印中。候補・recipe・seedを固定した後に一度使い、BF16と同条件で品質・複数seed・再実行の揺れを記録すること。
4. **実行形式:** 回転なし新枝では全205のint8符号＋FP32 scale保存・再構成が成立した。既存28対象は回転を含む複数artifactの合成。いずれもnative packed三値推論の証明ではない。
5. **速度・容量:** 品質を保つ候補ができてから、同じ実装・デバイス・warmup・prompt/出力長・回数でBF16と反復比較すること。理論サイズ、実ファイル、ピークRAM/VRAM、token/sを別々に報告すること。
6. **公開判断:** project licenseの`TBD`を権利者が決めること。コードのCI通過は公開許諾の代わりにならない。

現在の大きな研究上の論点は、**投影単位の誤差低下や単独品質合格が、全モデルの品質合格を予測しない**ことである。層7の個別4件はv4で通ったのに4件同時では落ちた。`q/k/up`の31対象候補はv4で通ったのにv5では2回同じ不合格だった。9月26日の全205共同学習では、品質以前に再開同一性も停止条件になった。品質崩壊の原因を「回転不足」「モデル規模」「目的関数のずれ」のどれか一つと断定する証拠はまだない。

## 11. 用語の早見表

| 用語 | このプロジェクトでの意味 |
| --- | --- |
| BF16 | bfloat16。ここでは固定ソースの重みと比較対象の推論dtype |
| 投影 / Linear | 入力ベクトルへ行列を掛ける部分。attentionの`q/k/v/o`、MLPの`gate/up/down`など |
| 正準205対象 | 研究比較のため固定した、テキスト側の205個のLinear投影。全パラメータではない |
| G128 | 各重み行を128要素ごとに分け、グループごとにスケールを持つ方式 |
| AbsMean | グループ内の絶対値平均をスケールにする基本手法 |
| hard ternary | 離散符号`-1/0/+1`が既に確定している状態 |
| fake quant | 三値符号から浮動小数点重みを再構成し、普通の行列演算で実行する研究経路 |
| Hadamard回転 | 直交変換で特徴成分を混ぜる方法。入力側にも対応変換が必要 |
| PPL | 文の予測しやすさを示すperplexity。この評価では低いほうが良い |
| exact match | 指示ケースへの回答が期待文字列と一致した割合。64問なので1問差は1.5625ポイント |
| collapse | 異常反復などの出力崩壊として検出された件数。固定ゲートはゼロを要求 |
| split | 校正・validation・testのデータ分割。候補選択に使ったtestは最終的な未開封testではない |
| fingerprint / SHA-256 | 入力・設定・成果物が同一であることを確認するhash。品質の良さ自体は保証しない |

**一文で言うと:** 全205候補の保存・再現性検証は進んだが品質ゲートは未達。旧BOSなし方式で通過した最大の部分候補は28投影で、新しいBOS付き全文new-devではその候補も不合格だった。
