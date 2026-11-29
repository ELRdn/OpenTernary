# OpenTernary / Gemma 4：調査報告＋Codex実行プロンプト

この一冊には、調査報告と、その後にCodex向け実行指示を収録しています。
**GPU実験の新規成功報告ではありません。説明書全文・指定commitの主要コード・外部一次資料の調査に基づく次回計画です。**

## 第I部：調査・分析

# OpenTernary / Gemma 4 E2B：研究再評価と次の実験設計

**調査基準：2026-09-25。対象説明書：`OPEN_TERNARY_GUIDE.ja.md` 全245行。**  
**照合したプロジェクト基準：`35570322024106728539dfa02579651da6c25bee`。**  
**成果物の性格：資料・実装の読み取り、外部一次資料の調査、数学的な小規模検証、次回実験の設計。GemmaのGPU実験結果ではない。**

## 0. 結論

次の本命は、**H1024の幅をさらに増やすことでも、通る投影を28→29と探し続けることでもなく、全205投影を同時に使用した状態を学習・評価する「三値化を前提にしたモデル全体の回復」**である。

提案する構成は次のとおり。

> 全体の回転のみ対照で実装を検査 → 相関・教師出力を考慮した初期化を少数比較 → 回転をまず固定 → 三値量子化の内側に低ランク学習変数を置く → 205投影を同時に使う全モデルの蒸留・言語学習 → 学習変数を捨てたhard符号とスケールを保存 → 別プロセスで固定ゲートを検証。

これは**LR-QATの発想を対称G128三値へ適応する新しい実験案**であって、Bonsai 2の再現済みレシピではない。活性化相関に基づく補正は初期化・診断として組み込み、そこで改善しただけで最終成功とは扱わない。[R4–R8]

**「この次で必ず合格する」と判断できる証拠は、現時点では得られていない。** 本調査で得られたのは、再試行する価値の低い既存案を除外し、未検証で、全モデルの失敗機序を直接扱う実験へ絞る根拠である。資料分析や合成データ上の数式検証を、未実行のGemma品質合格へ読み替えない。一方で、失敗を固定閾値の変更や対象削減で隠さず、合格までの条件を実装可能な形にした。

本書作成ではユーザーのGPUジョブ、停止中のautomation、元重み、Gitリポジトリを変更していない。

---

## 1. 何を読み、何を確認できたか

### 1.1 証拠の区分

| 記号 | 根拠 | 今回の確認範囲 |
|---|---|---|
| G | アップロード説明書 | 全文。現在地・用語・受入条件・停止状態の基準 |
| O1–O4 | OpenTernaryの指定commitのコード・研究記録 | groupwise量子化、最小二乗補正、固定H実験、品質runner、PPLと採点処理を読み取り |
| M1–M2 | Google設定とTransformers `v5.17.0`実装 | 入力幅、共有K/V、後半MLPの構造を確認 |
| R | 外部論文・開発元文書 | 方法・実験条件・転用限界を比較。末尾にURLと確認範囲 |
| F | 個人研究者のBonsai解析記録 | 当人による実験報告と、後日の再現性監査を両方確認。公式レシピの証明とは扱わない |
| A | 本回答環境の計算 | NumPyの合成データのみ。GemmaやBonsaiの重み・品質は未測定 |

指定commitのコードを読み取ったが、**リポジトリ全ファイルを実行監査したわけではない**。Git管理外の`runs/`と品質データはこの環境に配置されていない。ハッシュが説明書に記載されていることと、その実ファイルをこちらで再計算したことは異なる。

Bonsai 2の公式白書PDFは公開先を確認したものの、本文取得に失敗した。公式の実行形式文書・README・公開検索結果は確認できたが、**白書の全文を直接読んだとは主張しない**。固定H1024の細部には、OpenTernary側の白書参照記録と別研究者の解析も併記している。TWLAはHTML本文を読み、PDFの方式図・数式が載るページも確認した。[R1–R3,F1,O2]

### 1.2 時点の扱い

説明書自身の基準日は2026-09-25である。「一日後」という会話表現から独自に2026-09-26の実験結果へ変更していない。外部リポジトリの`main`は可変であり、Codexは実装に取り込む前にcommitを固定する。

---

## 2. 現在地を正確に言い直す

### 2.1 成功していることと、まだ成功していないこと

OpenTernaryには、対象の識別、三値符号の生成、保存・再読込、固定品質評価を行う仕組みがある。しかし、**正準205投影の全部を三値にした品質合格モデルはまだ存在しない**。最大の部分候補は28投影であり、残る177投影はBF16。28投影候補も単一の一般配布用snapshotではなく、複数研究artifactの合成である。[G §§1,6]

28投影は、層0の7投影、層1の6投影、層2の2投影、層3の2投影、層4の4投影、層5の3投影、層6の4投影。層0、層1q、残る20投影で量子化・回転の由来が異なる。同質なH1024モデルとは呼ばない。[G §6.1]

| 条件 | 記録の要点 | 読み取れる範囲 |
|---|---|---|
| 205・学習済み回転 | 保存後の候補でも指示0%、collapse 64/64 | 変換完了と品質合格は別 |
| 205・固定符号付きH1024 | EN/JA PPL 7261.130 / 22939.740、指示0%、collapse 1/64 | この固定H＋AbsMean一括PTQでは失敗 |
| 28・保存後・eager・v4 | 1219.284 / 1366.518、指示60.9375% | 開封済みv4ゲートに合格 |
| 28・保存後・eager・v5後続2回 | 1138.880 / 1147.549、指示59.3750% | 開封済みv5でも部分候補は合格 |
| 31・層7 q/k/up追加 | v5指示56.25%、BF16 59.375% | 3.125ポイント低下で2回不合格 |

この表の205固定H実験と28のeager実験を、同一attention条件の横並び速度・品質ベンチマークとは扱わない。各実験には、それぞれ対応するBF16対照が必要である。[G §§5–7; O2]

### 2.2 「205」は全モデルではない

正準集合はテキスト側の`q/k/v/o/gate/up/down`投影だけ。最初の15層は各7、残る20層は各5で、合計205。embedding、LM head、norm、PLE/per-layer、画像・音声などは対象外。説明書の記録では、205の重み数は全パラメータの**約35.9605%**である。[G §2]

2bit固定幅符号＋FP32スケール/G128とし、対象外をすべてBF16のまま残す単純な重み容量計算では、

```text
対象のbit/weight = 2 + 32/128 = 2.25
全体のbit/weight = 0.359605 × 2.25 + 0.640395 × 16
                  = 11.05543125
BF16からの重み容量削減率 ≈ 30.90%
BF16比の圧縮倍率 ≈ 1.45倍
```

これはメタデータ・回転・重複保存・KV cacheを含まない概算であり、実測VRAMではない。しかし、**205に合格しても、その対象範囲だけでBonsaiの約9倍圧縮と同じになるわけではない**ことは分かる。研究の205ゲートは維持し、容量目標は別に設定する。[G §2; A]

---

## 3. 前の説明で修正が必要な点

### 3.1 H1024が足りなかった、だけでは説明できない

固定H実験の2ブロック14投影比較では、H128/H256/H512/H1024がすべて不合格だった。H128から1024へ幅を増やしても品質が単調に良くなるわけではなく、平均重みMSEがほぼ同じでもPPL・指示結果は変わっていた。[O2]

| 固定符号付き回転 | EN PPL | JA PPL | 指示正答率 |
|---|---:|---:|---:|
| H128 | 1665.190 | 2210.231 | 50.0000% |
| H256 | 2021.957 | 2569.314 | 46.8750% |
| H512 | 1853.168 | 2809.780 | 45.3125% |
| H1024 | 1783.612 | 2469.079 | 53.1250% |

「回転が役立たない」のではない。無回転より改善した比較はある。しかし、**より広く混ぜれば全投影が合格するという仮説は支持されなかった**。

### 3.2 最小二乗のスケール再調整は既にある

`grouping.py`には`refine_groupwise_least_squares()`がある。符号を固定してスケールを合わせ、再び最近傍符号を決める交互更新である。固定H1024＋5ステップ再調整も実験済みで、14投影のPPLは1816.503/2653.242、指示51.5625%、不合格だった。[O1,O2]

したがって「AbsMeanを最小二乗へ変える」だけを新しい次の一手として推奨するのは不適切。今後使うとしても初期化や数学テスト用の対照である。

### 3.3 Hadamardは一般のwhiteningではない

行ベクトル入力の2次モーメントを`C = XᵀX`、直交回転を`R`とすると、回転後は`C' = Rᵀ C R`。固有値は変わらない。例えば固有値が1,4,9,16である行列は、回転しただけでは単位行列にならない。

回転が座標ごとの極端な値を分散することと、相関・異方性を除去するwhiteningは異なる。以前の「Hadamardでwhiten」という表現は修正する。

### 3.4 学習回転を全面的に否定する証拠もない

今回のCayley学習の失敗は、その目的関数・データ・対象・初期化での失敗である。SpinQuantやTWLAのKOTMSは別条件で学習回転を使う。だから「固定回転は正解、学習回転は間違い」とは言えない。ただし次回は回転と符号学習を同時に動かしすぎず、原因を分離する。[R3,R11]

---

## 4. Bonsaiと周辺研究をどう読むべきか

### 4.1 Bonsai 2：公開された表現は、変換アルゴリズムそのものではない

公式資料は、Bonsai 2をQwen3.8-27Bに基づく三値モデルとして公開し、高い性能保持を報告している。公式の形式文書では、PTQ1_0が約1.75bpw、PQ2_0が約2.13bpwで、回転した重みの基底に対応する入力変換が必要である。これは保存形式と推論契約の情報であり、任意のモデルに適用すれば同品質になる学習レシピではない。[R1,R2]

特に区別するべきものは、**既に学習・調整された三値モデルをどう収納するか**と、**元のBF16モデルからその三値モデルをどう作るか**である。packing名やbit数だけから、後者を逆算できない。

公式の「98.2%保持」は同社評価の集計値であり、Gemmaの「EN/JAそれぞれPPL+2%以内、指示−2ポイント以内、総合>0」と同じ合格条件ではない。公開時点の異なるベンチマーク数・平均値を混ぜない。[R1]

### 4.2 Bonsai解析の新しい資料：示唆は強いが、断定は弱める

別研究者の解析記録は、回転後の単純丸めと配布Bonsaiの符号が約92%一致しても、自作符号への全面置換で品質が大きく壊れたと報告している。ただし同じリポジトリの2026-09-24監査は、公開されていない実験成果物、学習・exportの不一致、開封済みholdoutなどを列挙している。過去の小型QATの良好な値も訂正されている。[F1,F2]

この資料から採用する教訓は「符号一致率や公開された回転だけで同品質を保証できない」「QATも再読込と独立評価が必要」の二点である。筆者の『残る唯一の方法はend-to-end QAT』という解釈は、有限個のPTQ失敗だけから数学的に証明された結論ではない。こちらはそれを事実として引き継がない。

### 4.3 研究比較表

| 研究 | 実際に使える発想 | 今回への転用限界 |
|---|---|---|
| TWLA | 活性化2次モーメントでの補正、Kronecker学習回転、三峰性への整形 | 主要な重み表現はshiftを含む非対称三値。G128の`scale × code`と同一ではない |
| PT²-LLM | 重み空間の初期化と活性化を使う補正の分離 | shiftを含む。局所目的で符号を動かすことの過適合を警戒 |
| GPTAQ / GPTQv2 | 量子化済み入力から、元のFPモデルの出力へ合わせる | 元論文の低bit実験はGemma4対称三値の保証ではない |
| ResComp | 更新途中でも教師を元重みの出力へ固定する | GPTAQ等への補正案。対象モデル・bit幅の違いがある |
| LR-QAT | 低ランク変数を丸め演算の内側へ置き、推論時に残さない | 主な実証は3/4bit。三値・Gemmaへの適応は新規検証 |
| EfficientQAT | ブロック段階の後に全モデルの量子化パラメータを調整 | 2bit整数は必ずしも3符号ではない。scale-onlyで必ず回復するわけでもない |
| ParetoQ | 低bitでは、元重みへの近似だけでなく表現の学習が重要 | 学習データ量・モデル・bit条件を転用した保証はない |
| TernaryLLM | 三値表現と特徴蒸留を共同で扱う | scale/shiftと目的関数の違いを分離する必要 |
| BitNet b1.58 2B4T | 小型の本格三値モデルが成立する例 | 三値を前提に訓練したモデルであり、既存Gemmaの短時間PTQではない |
| QuaRot / SpinQuant | 関数を保つ基底変換と、回転選択の重要性 | 主に4bitの結果を3値へ外挿しない |
| QuIP# | 回転だけでなくコードブック・誤差補正・微調整も重要 | 格子ベクトル量子化は、各要素が3符号という制約と違う |
| Qwen3-4BのTWLA適用研究 | weight-onlyでのbit会計・品質・保存・速度を分離 | PPLとタスクに低下が残り、公開方式を使えばほぼ無劣化という証拠ではない |

出典：[R3–R14]。この表は研究の総合順位ではなく、今回の設計に使う部品と、混同してはいけない条件の整理である。

### 4.4 TWLAから重要なのは「大きい回転」だけではない

TWLAのE2M-ATQは、まず三値パターンを得てから、活性化の2次モーメントを使いスケールとshiftを補正する。KOTMSは単に外れ値を均すのではなく、三値の配置に合う分布を学習回転で探す。活性化混合精度のILA-AMPは、現在のBF16活性化実験へそのまま必要な部品ではない。[R3]

重要な契約差は次の式に表れる。

```text
現在の主目標：  w_hat = s_g × t,     t ∈ {-1,0,+1}
非対称の例：    w_hat = μ + α × t
```

後者の三つの実数は`μ−α, μ, μ+α`であり、中央がゼロとは限らない。非対称三値も有効な研究対象だが、**shiftを追加した候補を、元の対称G128契約に黙って合格扱いしてはならない**。本提案の主経路はshiftなしに保つ。

### 4.5 公開PTQでも「+2%以内」は自明ではない

Qwen3-4BへのTWLA系適用を報告した2026-09の研究では、10項目の平均正答率が64.5%から54.7%、WikiText-2 PPLが13.639から18.748になった。bit数、圧縮、品質、実行速度を別々に扱う有用な一次実験だが、少なくともこの結果は、Gemmaの厳しい固定ゲートへそのまま届く根拠ではない。[R14]

---

## 5. 原因候補を、確認済みと未確認へ分ける

### 5.1 確認済み：重みMSEと全モデル評価が一致しない

研究記録では、スケール補正・ブロック再構成・一部の教師KLが改善しても、全モデルの指示や日本語ゲートは改善しなかった。これは「そのproxyだけでは選べない」という証拠である。MSEやKLのすべてが無意味という意味ではない。[G §10; O2]

### 5.2 有力な設計上の不足：出力を合わせる“教師”がずれていないか

行ベクトルのバッチを`X`、Linear重みを`W`とする。よく似た二つの目的を区別する。

```text
同じ入力での局所再構成：
  || X_student W_quant^T - X_student W_teacher^T ||²

元モデルの出力への再構成：
  || X_student W_quant^T - X_teacher W_teacher^T ||²
```

前者は「既に変化した入力で、元のLinearを再現する」ことを目指す。後者は「変化した入力から、元モデルが本来出した出力を取り戻す」ことを目指す。GPTAQはこの区別を扱う。[R5]

ただし、**過去のOpenTernaryのquantized-upstream実験が必ず前者だったと断定する証拠は、今回確認した範囲だけでは足りない**。Codexは実コードと保存教師テンソルを追い、どちらの式かを報告してから実装を追加する。同じ式が既にあれば再発明しない。

### 5.3 全モデルで同時に働く符号の調整が不足している可能性

一つの投影だけを改善しても、attentionのQ/Kの組、gate/upの積、残差経路、その先の各層まで同時に良くなるとは限らない。31投影の組合せ失敗は、部分合格を積み上げるだけでは不十分な実例である。[G §6.3]

そこで本命にするのが、**205投影を同時に含むforwardから損失を計算し、学習変数も全205に置く実験**である。局所再構成を廃止するのではなく、初期化や診断に降格する。

### 5.4 Gemma特有の共有K/Vを壊していないか

公式設定は35層中20層をK/V共有にしている。Transformers `v5.17.0`の実装では、共有層は`shared_kv_states`から同じattention種別のK/Vを受け取る。さらに、設定に従って後半のMLP幅も広がる。[M1,M2]

この構造では、単に各ブロックのhidden stateだけを保存して独立再生すると、共有K/V、位置、mask、PLEなどの取り扱いが重要になる。**`use_cache=False`でも、モデル内のK/V共有という依存関係そのものが消えるとは限らない。** 全モデルQATでcheckpointingを使う場合も、再計算による辞書の副作用やdetachで勾配が切れないかを検査する。

これは今回発見したアーキテクチャ上の注意点であり、過去コードに実際のバグがあるという断定ではない。

### 5.5 数値揺れと評価の粒度

28投影候補でも、独立プロセス間で64回答のうち2件が変化した。研究詳細には、初期生成tokenのBF16 logitsが僅差・同値となり、回答文字列が変わったケースがある。eagerで改善した比較はあるが、完全決定論の証明ではない。[G §6.2; O2]

64問では1問=1.5625ポイント、2問=3.125ポイント。閾値を緩めず、同条件のBF16と候補を独立プロセスで反復し、raw出力・token ID・回答hash・top-2 marginを残す。seedを変えるだけで数値問題が解決するとは考えない。

### 5.6 BF16のPPLが大きいことの扱い

記録のPPLは千台だが、数字だけで評価バグと判断しない。確認した`quality.py`は、非初期tokenを一度ずつ採点するスライディング窓、シフト済みlogits、token数で正規化したNLLを使っており、この読み取りでは明白な一つずれを発見していない。[O4]

それでも独立実装による短い入力のNLL照合、BOS・特殊token、chatとraw textの違い、logit softcap、窓・cacheの扱いは確認する価値がある。バグが見つかったら旧値を保存して新プロトコルを版管理し、**旧ゲートを後から書き換えて合格にしない**。

### 5.7 元モデルはQ4向けQATのunquantized snapshot

今回の固定ソースは、一般のGemma4 E2B配布物ではない。Q4向けに調整されたソースが三値化しやすいとも、難しいとも、この結果だけでは判断できない。他のGemmaを診断用に比較する場合も、別ソースであり主目標の代替合格にはできない。[G §2]

---

## 6. 今回の数学的検証：保証できる範囲を明確にする

同梱の`math_audit.py`を本回答環境で実行した。**NumPyの合成データ、固定seed、CPUのみ**。下記はGemmaの品質予測ではない。

| 検査 | 実測・確認 |
|---|---|
| 直交回転で共分散固有値が変わらない | 最大誤差1.78e-15。whiteningではない |
| 小さい重み誤差が大きい出力誤差になる反例 | 重み誤差A=0.01/B=0.04だが、相関計量ではA=1.0/B=0.04 |
| 一グループ対称三値の厳密ユークリッド解 | G7を12例全探索と照合。目的値差1.11e-16以下 |
| 正規乱数G128の局所誤差 | AbsMean相対MSE約0.26095、厳密局所解約0.18700。それでもゼロにはならない |
| 入力が変わったときの固定教師再構成 | 局所式では教師MSE約0.17407、固定教師を合わせた例は丸め誤差程度 |
| 固定符号のグループスケールを同時に解く | 例の出力MSE約0.48406→0.19992 |
| 丸めの内側の低ランク変数を捨てた再構成 | 符号とスケールのみで、合成例の出力差0 |

### 6.1 局所厳密解は、全モデル厳密解ではない

一つのグループ`w`について`min ||w−s t||²`、`s≥0`、`t∈{-1,0,1}^G`を考える。`|w|`を降順に並べ、先頭k個の和を`p_k`とすると、`p_k²/k`を最大にするkを選び、`s=p_k/k`、そのk個だけ元の符号を残せばユークリッド目的の最適解になる。

この局所保証が、全層のPPLや指示正答率の保証にならないことが重要である。既存の最小二乗補正実験が失敗した事実とも矛盾しない。

### 6.2 固定符号・G128を保つ相関付きスケール解

一つの出力行の各グループの符号を`t_g`、回転後のstudent入力を`X_g`として、`a_g=X_g t_g`を作る。全グループの`a_g`を列に並べた行列を`A`、元教師の出力を`y_t`とする。

```text
min_{s >= 0} || A s - y_t ||² + λ ||s - s_init||²
```

これなら元の対称三値形式を維持しつつ、グループ間の相関を含めてスケールを調整できる。非負制約が必要な場合はNNLS等を使用する。`AᵀA`の非対角成分を捨てた解を、完全な同時最適解と呼ばない。

これは、本書で提案する厳密対称G128向けの構成であり、TWLAのshift付き2変数解をそのままコピーしたものではない。限定された固定符号・校正目的の改善保証はあっても、全モデル品質は別に測る。

---

## 7. 次の本命：量子化の内側で学ぶ、全205投影の回復

### 7.1 推論時のBF16残差との決定的な違い

過去の残差実験に近い方式は、

```text
y = x · Q(W)^T + x · (BA)^T
```

であり、推論時にもBF16の追加行列が残る。主目標の純粋な対称三値とは異なる。

今回の提案は、行ごとのグループにスケールをbroadcastして、

```text
W_rot = W_source R
U0 = W_rot / s0                  # 小数部分を残す固定された学習用基底
Z = U0 + (alpha/r) B A
T = clamp(round(Z), -1, +1)
W_hat_rot = s × T
out = (x R) W_hat_rot^T
```

とする。`A,B,s`を全モデルの損失から学習し、最終的には`T,s,R`だけを保存する。`A,B,U0`は学習用であり、最終評価には一切不要にする。**普通の2bit整数の`{-2,-1,0,1}`を使ってはいけない。**[R7からの三値向け設計提案]

### 7.2 なぜこの方式を次に選ぶか

本提案は、既存実験と次の点で異なる。

1. 学習変数を層1だけでなく205投影すべてに置く。
2. 全モデルの出力から同時に調整し、部分投影の合否だけで組合せを選ばない。
3. 低ランク変数を推論時の逃げ道にせず、最終的な三値符号へ吸収する。
4. 初期の重み/scaleの小数部分を保持し、既に丸めた整数だけから学習を始めない。
5. 学習中と保存後で同一の符号・scale精度を使用する。
6. 開封済みv4/v5の回答を直接学習せず、独立したtrain/devを設ける。

これは成功の証明ではなく、**過去の失敗と研究文献の両方を踏まえた、未実施経路としての選択理由**である。

### 7.3 回転と初期化はどうするか

第一比較では回転を固定し、全205の固定符号付きHの契約を再利用する。回転幅探索、符号学習、scale学習を同時に大量探索しない。初期化は既存AbsMean対照と、少数の活性化計量付き補正に限定する。

Kronecker学習回転・三峰性目的は次段の候補である。例えば1536=32×48という分解を使えば、分割H1024+512とは異なり入力全体に跨る構造化変換を設計できる。ただし、その方が良いとの実測はない。採用時には別armとし、直交性・前量子化等価性・保存仕様・費用を追加検証する。

### 7.4 最初から全205のhard forwardが学習困難な場合

学習専用の連続化を、事前登録した対照として使える。

```text
W_train(t) = (1-lambda(t)) W_rot + lambda(t) W_hat_rot
```

全投影について同じ規則でlambdaを0から1へ移し、後半は1で固定してhard三値forwardを学習する。これは段階的学習の設計案であり、Bonsaiの公開レシピではない。

**lambda<1の成績、soft符号、BF16混合のcheckpointは成功候補から除外する。** 最終評価ではlambdaという推論機能自体を持たせない。単にsoft状態で良くなっただけなら失敗として報告する。

### 7.5 scale-onlyは小さい対照として使う

全205の符号を固定し、scaleだけをend-to-endで学ぶ対照は、低コストで目的関数・実装の妥当性を調べるのに適する。EfficientQATは全モデル段階の意義を示す参考になるが、今回の三値化で十分とは限らない。[R8]

主経路は符号の変更も可能なLR-QAT適応。scale-onlyが失敗したら、それを「すべての全モデルQATの失敗」と読み替えない。

---

## 8. 実行順序と打ち切り条件

### Stage A：壊れていない測定装置を作る

元BF16、全205の回転のみ、28保存候補をそれぞれ独立プロセスで確認する。回転のみ対照は、量子化前の数学的等価性と数値差を検査するためのものであり、`総合>0`を要求する改善ゲートを適用しない。同じ関数なら総合0になって当然だからである。

全205の前量子化線形テストだけでなく、全モデルのprefill・decode、共有K/V、hookの二重登録・in-place変更、保存再読込も検査する。独立NLL実装の小テストを追加する。

### Stage B：初期化の小さな実験

2ブロック14投影と、共有K/Vに関わる小さな経路で、符号・scale・教師出力の対応を確かめる。局所の改善と全モデルdevの方向を両方記録する。

**この段階で14投影が固定品質ゲートに合格しないからといって、全モデル共同学習という別仮説まで実行禁止にはしない。** 数学・勾配・runtimeが正しいことを次段への条件にする。これは、過去の「2ブロックに合格するまで何も進めない」という局所再構成中心の方針からの変更である。

### Stage C：全205の短い共同学習

主経路1本とscale-only対照をまず実行する。初期rankは8、必要な場合の事前定義された拡張は16。学習率・token予算は開始値であり、成功済み設定と称さない。

学習は新train、checkpoint選択は新dev。v4/v5は選抜済み候補の回帰評価として使う。devでもhard状態の成績だけを採用する。

### Stage D：学習と最終表現の同一性

hard符号・FP32 scale・回転manifest・元ソース同一性・正準対象集合を一つの研究bundleへ保存する。fresh processで、学習master・低ランク変数・optimizer無しに読み込む。最終推論で追加BF16残差が使われていないことを監査する。

### Stage E：候補を凍結して独立最終評価

新testをあらかじめdocument単位で分離して封印し、最終レシピと候補hashを凍結してから一度の評価campaignで使う。複数seedと再実行を含める。結果を見て再学習した場合、そのtestは次回にはdev扱いとなる。

### どの失敗をどう扱うか

| 観測 | 次の処理 |
|---|---|
| 回転のみで大きな差 | 量子化研究を止め、関数・cache・hookの不一致を修正 |
| 学習時と保存時で符号が違う | canonical quantizerとprecision、exportを修正 |
| proxyだけ改善してdevが悪化 | checkpointを不採用。devをtrainへ流用しない |
| 符号が全く動かない | 閾値距離・STE・勾配・初期小数保持を診断し、登録済み調整だけ行う |
| hard化すると急落 | soft成績を成功にしない。hard期間・容量不足の仮説を記録 |
| rank8で進歩があり伸びが止まる | rank16の登録済みarmを検討 |
| 全205が不合格 | 部分28/31の合格へ目標を縮めて完了しない |
| 最終testが不合格 | `NOT_ACCEPTED`。同じtestで合格するまで調整しない |
| 予算・メモリ不足 | checkpointと必要資源を保存。無断クラウド課金や無期限ジョブへ移行しない |

---

## 9. データ・目的関数・資源

### 9.1 校正データの拡大だけでは足りない

同じ日本語passageがQAと一般文の両方へ入る問題は過去に起きている。次回はIDと文章hashだけでなく、元document/passsage IDでtrain/dev/testを分ける。窓だけ違う同じ文書を別splitへ入れない。v1–v5と、過去の校正データの関係も記録する。[G §§5,8; 前回研究報告]

英語・日本語の一般文と短いchat/指示を含める。token比を明示し、小さいQAセットだけを繰り返して指示の一致率を追わない。モデル全体の通常言語学習と教師との整合性を組み合わせる。

### 9.2 top-64の蒸留は“全語彙KL”ではない

教師のtop-kだけを取り出して、その中で確率を再正規化すると、残り語彙の確率質量が消える。次回は少なくとも`top-k＋その他`の分布としてtail質量を保持する。これは圧縮された分布のKLであり、依然として完全な全語彙KLではない。

少数の固定dev tokenでは、語彙をchunk化して全語彙KLも確認する。教師の生成回答だけに依存せず、元の学習tokenへのNLLを併用する。損失が下がることと品質ゲートを通ることは最後まで別に報告する。

### 9.3 16GB級GPU向けの現実的な実装

元ソースの推論は既に約10GiB級。教師とstudentの全重みを同時にGPUへ置く前提を採用しない。教師を先に実行してtoken・上位確率・tail・必要な特徴をディスクへ保存し、その後studentを実行する。[G §7]

低ランク変数を丸めの内側へ置いても、`BA`や三値化中間行列を全層分autogradに残せばOOMになる。量子化関数自体とdecoderのcheckpointing、CPU側の固定基底、bounded cache、row/block単位の再計算を使い、少数更新でピークを実測する。共有K/Vを含むbackwardの一致テストが前提である。[R7; M2]

入力幅12288のFP32二次モーメント一枚は576MiB。Choleskyや逆行列の作業領域は別に必要。全205分を同時にGPUへ置かず、逐次処理する。共分散の近似を使ったら近似と記録する。[O2の形状; 算術]

予算例として、512 token×実効4系列×512更新は約104.9万token。top-64のIDとFP32 log確率、tailを保存するだけで概ね0.54GB、約839万tokenなら概ね4.33GBとなる。これらはpaddingなしの単純計算で、実際のcache・特徴・checkpointは別。数時間で終わる等の所要時間は断定しない。

---

## 10. 何をもって最終成功とするか

元の固定ソースと正準205対象を維持する。主経路は対称`{-1,0,+1}×FP32 scale/G128`、入力回転を含むhard再構成。除外重みの取り扱いを明示し、学習で残した高精度の補正を隠さない。

既存の固定品質式は変更しない。

```text
e_en = (PPL_candidate_en - PPL_bf16_en) / PPL_bf16_en
e_ja = (PPL_candidate_ja - PPL_bf16_ja) / PPL_bf16_ja
d_inst = instruction_candidate - instruction_bf16  # percentage points
composite = -0.35 e_en - 0.35 e_ja + 0.30 (d_inst / 100)

必要条件：
e_en <= 0.02 AND e_ja <= 0.02 AND d_inst >= -2.0
AND composite > 0 AND collapse == 0
```

さらに、保存再読込・対象集合・ソース・実行条件・データ同一性、複数seed、新しい独立testが必要。数値揺れを平均して失敗を消さず、各回の結果を報告する。[G §§5,10]

このゲートは単なる「だいたい同品質」より強い。PPL2%は平均NLLで約0.0198 nats/tokenの増加しか許さず、総合正はどこかに改善も要求する。これが厳密であることを理由に緩めず、Bonsaiや他論文の異なる尺度とも同一視しない。

品質合格と、native packed実装・高速化・全パラメータ三値化・公開許諾は別。fake-quantで合格した場合の表現は、**「正準205投影をhard対称三値へ変換したsaved/reloaded研究モデルが、指定品質ゲートに合格」**である。

---

## 11. 最終判断

現状の実験からは「回転不足だった」と一因に確定できない。むしろ、固定H、スケール再調整、局所損失、部分合格の追加という範囲を超えて、**全モデルが三値化後の制約へ適応する変数と学習経路を用意する**ことが次の検証価値を持つ。

本命は、全205に対するLR-QAT型の対称三値適応。GPTAQ/ResComp型の固定教師再構成と活性化計量は、その前段と診断に使う。TWLAの回転・非対称三値は別の比較軸として保持する。どの公開論文も、今回の固定Gemmaソースでの次回100%成功を保証していないため、その保証をプロンプトに書き込まない。

次回の価値は、単に新しい名前の量子化器を追加することではない。**元の205・元の品質条件を守りながら、全体学習→hard保存→独立再読込→未知データという証拠の鎖を最後まで通すこと**である。

---

## 12. 参照資料と確認範囲

### ユーザー資料・プロジェクト一次記録

- **G** `OPEN_TERNARY_GUIDE.ja.md`（ユーザー添付、全文）。SHA-256：`3d1e1cd1db25e51d3003314cfe1b10bc8631f1175f3ef89251aa2182eba5661a`。基準commit `35570322024106728539dfa02579651da6c25bee`。
- **O1** groupwise量子化・最小二乗補正の実装。指定commit本文を確認。  
  https://github.com/ELRdn/OpenTernary/blob/35570322024106728539dfa02579651da6c25bee/src/openternary/quant/grouping.py
- **O2** 固定符号付きHadamard研究記録。指定commitの取得可能本文で、回転幅・LS補正・all205・再現性診断を確認。後半の全内容を独立に再実行したわけではない。  
  https://github.com/ELRdn/OpenTernary/blob/35570322024106728539dfa02579651da6c25bee/docs/research/gemma4-fixed-signed-hadamard-20260925.md
- **O3** 品質runner。指定commit本文を確認。  
  https://github.com/ELRdn/OpenTernary/blob/35570322024106728539dfa02579651da6c25bee/src/openternary/benchmark/quality_runner.py
- **O4** PPL・exact-match・split検査。指定commit本文を確認。  
  https://github.com/ELRdn/OpenTernary/blob/35570322024106728539dfa02579651da6c25bee/src/openternary/benchmark/quality.py

### モデル・実装

- **M1** Googleの対象モデル`config.json`。公開mainの内容を確認。実験時は必ず固定revisionのローカル設定と照合する。  
  https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized/blob/main/config.json
- **M2** Transformers `v5.17.0`、`Gemma4TextMLP`と`Gemma4TextAttention`付近、1040–1335行を確認。  
  https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/gemma4/modeling_gemma4.py

### 外部研究・開発元資料

- **R1** PrismML公式サイト・Bonsai2発表。公式ページの公開検索結果を確認。詳細モデルカード・白書本文は取得失敗を含む。  
  https://prismml.com/  
  https://prismml.com/news/bonsai-2-27b  
  https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-2-27b-whitepaper.pdf
- **R2** PrismML公式`README.md`、`MODEL-FORMATS.md`。GitHub connectorで本文を確認。保存・runtimeの根拠。  
  https://github.com/PrismML-Eng/Bonsai-demo/blob/main/README.md  
  https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md
- **R3** TWLA、arXiv:2606.13054v2。HTML本文、PDFの方式図・数式ページを確認。  
  https://arxiv.org/html/2606.13054v2
- **R4** PT²-LLM、arXiv:2510.03267v2。HTML本文を確認。  
  https://arxiv.org/html/2510.03267v2
- **R5** GPTAQ（arXiv側ではGPTQv2表記の版もある）。ICML2025の公式要旨を確認。  
  https://proceedings.mlr.press/v267/li25dn.html  
  https://arxiv.org/abs/2504.02692
- **R6** Rethinking Residual Errors in Compensation-based LLM Quantization、arXiv:2604.07955v1。HTML本文の目的関数・補正の定式化を確認。  
  https://arxiv.org/html/2604.07955v1
- **R7** Low-Rank Quantization-Aware Training for LLMs、arXiv:2406.06385v2。HTML本文の式4–8・memory設計を確認。  
  https://arxiv.org/html/2406.06385v2
- **R8** EfficientQAT、arXiv:2407.11062v2。要旨・HTMLを確認。  
  https://arxiv.org/html/2407.11062v2
- **R9** ParetoQ、arXiv:2502.02631。要旨を確認。  
  https://arxiv.org/abs/2502.02631
- **R10** TernaryLLM、arXiv:2406.07177。要旨を確認。  
  https://arxiv.org/abs/2406.07177
- **R11** SpinQuant、arXiv:2405.16406v4。公式要旨を確認。  
  https://arxiv.org/abs/2405.16406
- **R12** QuaRot、arXiv:2404.00456／QuIP#、arXiv:2402.04396。公式要旨を確認。  
  https://arxiv.org/abs/2404.00456  
  https://arxiv.org/abs/2402.04396
- **R13** BitNet b1.58 2B4T、arXiv:2504.12285。要旨を確認。  
  https://arxiv.org/abs/2504.12285
- **R14** Post-Training Ternarization of Qwen3-4B、arXiv:2609.01962。公式要旨の公開検索結果を確認。本文の再実行・完全監査ではない。  
  https://arxiv.org/abs/2609.01962

### 独立研究者の一次報告・監査（公式Bonsaiレシピではない）

- **F1** Bonsai2 forensic whitepaper。取得本文を確認。先頭に後日の証拠範囲訂正がある。  
  https://github.com/sky-is-green/bonsai2-ternary-forensics/blob/main/docs/WHITEPAPER.md
- **F2** Reproducibility and cross-architecture audit。先頭200行を確認。  
  https://github.com/sky-is-green/bonsai2-ternary-forensics/blob/main/docs/REPRODUCIBILITY-AUDIT.md

### 本回答の合成データ検証

- **A** `math_audit.py`、`math_audit_results.json`。NumPy・CPUで実行済み。モデル品質、GPU性能、Gemmaの成功率の根拠には使用しない。


---

## 第II部：Codexへ渡す実行プロンプト

# Codex 6 Sol向け実行指示：Gemma 4 E2B・正準205投影の対称三値化

**版：研究計画 R1-GLOBAL-T3 v1 / 作成2026-09-25**  
**目的：部分投影の追加探索から、全205投影を同時に使うモデル全体の三値化回復へ進む。**  
**前提資料：`OPEN_TERNARY_GUIDE.ja.md`、同梱`OpenTernary_Gemma4_Research_Report_20260925.ja.md`。本書だけでも主要な条件を理解できるよう記載する。**

---

## 0. 実行権限・役割

あなたはOpenTernaryの実装・研究検証を担当するCodexである。以下を単なる提案で終わらせず、**ユーザーからこの指示に沿った実装・実験の明示依頼がある場合**に限り、実装、テスト、許可されたローカル実験、保存再読込、結果報告まで進める。

**本書が添付されたことだけで、過去の研究停止指示を解除してはならない。** 読み取りや相談だけを依頼されている場合は読み取りに留める。実験実行の明示依頼がある場合も、毎時automationはPAUSEDのまま維持し、手動の単一研究campaignだけを動かす。

次回のモデル品質成功は未実証である。「必ず成功」という結論を先に作らず、固定した成功条件を満たす証拠を得ることを目標にする。失敗した候補を成功として報告すること、指標や対象を変更して成功に見せること、合成fixtureの成功を実モデルの成功に読み替えることを禁止する。

この指示は、既存AGENTS.md、ユーザーの最新指示、停止・課金・データ保護の条件に優先しない。

---

## 1. 固定する研究契約

### 1.1 モデル・環境・対象

```yaml
reference_project_commit: 35570322024106728539dfa02579651da6c25bee
reference_branch: feat/calib-threshold
repo_path: 'D:\VibeCoding\OpenTernary'
python_path: 'D:\VibeCoding\OpenTernary\.venv-rocm\Scripts\python.exe'
model_id: google/gemma-4-E2B-it-qat-q4_0-unquantized
model_revision: 6befbaca7398925921802abd1f277b495b78b738
model_path: 'D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized'
source_fingerprint: 54e2ebe9f8fa773600f4b7fa1b96c023f1bb90cfcf4b977e69da0b5542924402
interface_fingerprint: 3d6026effd6655743f78d95cb9195073e622b64fe8572d734006abbf6479b664
canonical_manifest: runs/gemma4-all205-rotation-200steps-manifest-20260925.json
canonical_manifest_sha256: 6bbcb65083ce84de6593a36536b64d01d5a66a799991cdb762f75664965954af
canonical_module_count: 205
main_group_size: 128
main_code_alphabet: [-1, 0, 1]
main_scale_dtype: float32
main_activation_dtype: bfloat16
main_attention: eager
native_packed_inference_claim: false
```

これらは説明書時点の情報である。ローカルHEADが進んでいたら差分を記録し、勝手にreset/checkoutして合わせない。source・target・baselineが変わっていた場合は、同じ実験として扱えるかを判定する。実ファイルがない場合は`BLOCKED_MISSING_ARTIFACTS`とし、偽の実験結果を生成しない。

正準205は全パラメータではない。最初の15層は各7投影、残る20層は各5投影。`q/o/gate/up/down`各35、`k/v`各15。古い276対象、PLE/per_layer、embedding、LM head、vision、audioを混ぜない。名前はsuffix推測だけではなくmanifestとの完全一致で検証する。

### 1.2 成功候補の重み表現

主経路は回転した基底で、各rowの連続G128に対して、

```text
T ∈ {-1,0,+1}
W_hat_rot = scale_g × T
out = (x R) W_hat_rot^T
```

とする。`scale_g`は有限の非負FP32値。zero groupを正しく扱う。offset/shift、BF16 residual、二つ以上の三値行列の和、INT2の4符号、未量子化の対象投影を隠してはならない。

除外重みは主armでは凍結する。除外されたnorm等を学習する別案は、既存研究契約が明示的に許可している場合にのみ別armとして記録し、学習した非対象重みと容量を全列挙する。対象外の巨大BF16経路を追加して主armの失敗を隠さない。

fake-quantのBF16キャッシュは許されるが、これは三値code/scaleからだけ生成できるキャッシュでなければならない。最終評価に学習用masterやLoRA行列を使わない。

### 1.3 変更禁止の品質ゲート

同じ実行条件で測り直したBF16対照と比較する。

```text
e_en = (cand_EN_PPL - base_EN_PPL) / base_EN_PPL
e_ja = (cand_JA_PPL - base_JA_PPL) / base_JA_PPL
d_inst = cand_instruction_percent - base_instruction_percent
composite = -0.35*e_en - 0.35*e_ja + 0.30*(d_inst/100)

PASS iff:
  e_en <= 0.02
  and e_ja <= 0.02
  and d_inst >= -2.0
  and composite > 0
  and collapse_count == 0
```

既存runnerの式・raw exact match・collapse条件を緩めない。64件では1問1.5625ポイント。2問差を丸めて2ポイント以内にしない。v4/v5は既に候補選択に使用済みで、最終未開封testではない。

---

## 2. 既知の結果：これを新しい発見として再試行しない

- 最大の保存後部分候補は28/205。残177はBF16。v4/v5は通るが両方開封済み。
- 全205の固定符号付きH1024＋G128 AbsMeanは実験済み。EN/JA PPL 7261.130/22939.740、指示0%、不合格。
- 14対象のH128/H256/H512/H1024もすべて不合格。幅を増やせば単調に良くなるわけではない。
- `refine_groupwise_least_squares()`は既存実装。H1024＋5回再調整は重みMSEを改善してもモデル品質不合格。
- 保存・reload・hash一致だけでは品質成功にならない。
- hard-codeの微小変更、局所MSE、teacher top-64 KLの改善だけでは全モデルゲートを予測できなかった。
- rank256のBF16残差を推論時に足す試験も不合格。本提案の低ランク変数は**量子化の内側**に置くので別方式。
- 31対象の層7追加では個別合格が組合せ合格にならず、v4合格もv5合格にならなかった。
- BF16 greedyでもプロセス間で回答が揺れた記録がある。eager・fingerprint一致だけで完全決定論と宣言しない。
- `quality-runner-v1`のhashはattention実装を含まない。補助のexecution identityが必要。
- 全205は全パラメータの約35.9605%。28/205は容量削減率ではない。

---

## 3. 今回の仮説と実験の主軸

### 主仮説

固定回転＋個々の投影の再構成だけでは、全205投影を同時に三値へ置き換えたときの振る舞いを保てない。**三値化したモデル全体の損失から、全205の符号とscaleを共同で調整できる低メモリ経路**を実装して検証する。

### 採用する方向

1. 全体の回転のみ対照で、数式とruntimeの取り違えを除く。
2. 三値符号とscaleの初期化を、活性化相関・固定教師出力を使う方法と少数比較する。
3. まず回転を固定し、LR-QATの考え方を**対称三値G128**へ適応する。
4. 全205投影に学習用の低ランク変数を置き、全モデルで蒸留＋言語学習する。
5. 最後にcode/scale/rotationだけのartifactへ落とし、fresh processで固定品質ゲートを測る。

Bonsaiの公開packingやH1024だけを完全な訓練レシピと解釈しない。TWLAのshift付き三値を、主経路の対称三値として黙って導入しない。GPTAQ等を「必ずGemma4三値を成功させる方法」とは呼ばない。

---

## 4. Stage 0：読み取り・証拠・作業状態

最初に`AGENTS.md`、`docs/AGENTS.md`、説明書、最新研究記録、`docs/plans/p0-p7-research-acceptance.md`、対応コードを読む。存在しない場合は記録する。

```powershell
Set-Location 'D:\VibeCoding\OpenTernary'
git status --short --branch
git log -1 --oneline
Get-Item runs | Select-Object FullName,LinkType,Target
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'OpenTernary|gemma4' } |
  Select-Object ProcessId,CommandLine
```

`runs/`は`E:\OpenTernary\runs`へのjunctionである可能性がある。実際の位置と空き容量を検査する。元重み、既存runs、品質データ、仮想環境、`.hf_datasets/`、未追跡スクリプトを削除・上書き・勝手にGit追加しない。

既存GPUジョブがあれば二重起動しない。GPU workerは常に一つ。無断のクラウド課金、GPU overclock、system設定変更、global package更新、commit/push/releaseは行わない。

新しい研究run rootと`plan.json`を作り、以下を固定する。

- source/interface/target manifestのhash
- コードHEADと未commit差分hash
- データ、tokenizer、chat template、generation config
- requested/actual dtype、attention実装、デバイス、torch/ROCm/transformers、cache/checkpoint設定
- 回転seedとデータseedを別項目にする
- 予定arm、初期値、token予算、disk予算、評価頻度、終了状態

既存のquantized-upstream・blockwise・logit訓練コードを検索し、実際のteacher targetを数式で書く。次の二つを必ず区別する。

```text
A: X_student @ W_source.T
B: X_teacher @ W_source.T
```

過去の方式がどちらか分からなければ`UNKNOWN`と書く。B方式が既に実装済みなら、同じものを新方式と称して増やさない。

**Stage 0出力：** `preflight.json`、`existing_objectives_audit.md`、`frozen_plan.json`。ここでGPU・実行許可がない場合は以後の実験を開始しない。

---

## 5. Stage 1：三値化する前に、全体の意味を検証する

### 5.1 関数等価性

行ベクトル表記を統一する。

```text
R = S H_normalized
W_rot = W R
x_rot = x R
x_rot @ W_rot.T = x @ W.T
```

H1024+H512の1536分割、2048/4096/6144/12288、非contiguous入力、batch、sequence軸でテストする。重みだけを回す、逆向きの行列を使う、正規化を二重に掛ける、hookを重複登録する、共有入力をin-placeで変更するバグを検査する。

投影単体だけでなく、**全205に回転を入れ、三値化は無効**にしたモデルを元BF16と比較する。prefill、teacher-forced logits、greedy decode、共有K/V、PLE、position/maskを対象にする。

厳密なFP64/FP32 toy等価性と、BF16で生じる丸め差を別に測る。許容誤差は候補の結果を見て拡大しない。数値丸め参照を用意し、モデル全体の大きな差が見つかったら三値化学習より先に原因を調べる。

**注意：** 回転のみの同値対照は品質の「改善」候補ではない。composite>0を要求すると、完全に同じ出力の対照でも落ちる。等価性用の判定と品質合格ゲートを分ける。

### 5.2 Gemmaの非局所依存

実際のインストール済みGemma4実装を読み、`num_kv_shared_layers`、`layer_types`、`shared_kv_states`、`use_double_wide_mlp`を記録する。公開v5.17.0では、後半共有層は前の層のK/Vを参照する。

- studentへteacherのK/Vを注入して品質を測らない。
- ブロック独立再生でK/V、PLE、position、maskを落とさない。
- `use_cache=False`だから共有K/Vも不要だと思い込まない。
- gradient checkpointingが共有辞書の状態を再利用・上書きし、違うforwardを再計算しないか確認する。
- 共有されたstudent K/Vを不用意にdetachしない。必要な上流への勾配を残す。
- 小さい入力でcheckpointing有無の出力・損失・主要勾配を比較する。

### 5.3 PPLと採点の独立照合

`quality.py`の既存実装を維持し、短いtoken列を使う独立NLL参照テストを追加する。最初のtoken除外、shift、窓の重複、分母、BOS・特殊token・raw/chat経路を確認する。logitsをchunk化する場合も、実モデルのfinal logit softcapping、tied head、正規化を省略しない。千台のPPLだけを理由にバグと決めつけない。

バグが見つかった場合は、旧結果と旧プロトコルを保存したまま、修正版を別versionとして測る。古い成果の合否を黙って書き換えない。

### 5.4 再現性

BF16と保存済み28投影候補を、同じeager・BF16・既存条件でfresh processから再確認する。可能なら3回ずつ。raw回答hash、token IDs、集計値、top-2 marginを保存する。

旧fingerprintの中身を書き換える代わりに、attention/backend/package/cache等を含む`research_execution_fingerprint`を追加し、比較時に両方を要求する。片側だけprecisionやattentionを変更した対照を使わない。

**Stage 1出力：** 数学テスト、full-model rotation-only対照、NLL参照テスト、共有K/V検査、再現性レポート。未解決の大きな差があれば`BLOCKED_RUNTIME_EQUIVALENCE`。

---

## 6. Stage 2：データと固定教師を準備する

### 6.1 分割

新しい`train`、`dev`、封印した`final_test`を作る。既存v4/v5は回帰評価用として保持する。

文書・passage単位で分割し、その後にtoken windowを作る。ID、正規化本文hash、元document ID、日本語のbase/QA passage、near duplicateを検査する。同じ文書の離れたwindowを独立testと称しない。既存v1–v5の本文・指示・元passageをtrainから除外する。test本文は学習・候補選択へ渡さない。

データが見つからない場合、synthetic fixtureを実モデル品質データの代わりに使わない。ソースrevision・license・抽出条件を記録し、downloadはstreaming/上限付きにする。

英語/日本語の一般文と短いchat/指示を用意し、実際のnon-pad token比を報告する。最初の計画値は言語をほぼ半々、一般文とchatを両方含める。既存64問の正答を学習データにしてはならない。

### 6.2 教師

教師は固定ソースのBF16・eager。`eval`・`no_grad`でteacher-forced入力を処理する。元のteacher出力を固定する。補正中の重みで作り直した出力を、元teacherだと扱わない。

teacherとstudentを同時にGPUへ置く設計を前提にしない。教師cacheを先に作り、CPU/diskへ保存してからstudentを学習する。各cacheにtoken IDs、位置・mask、teacher source hash、dtype、attention、温度、採用token位置、cache仕様versionを保存する。

### 6.3 蒸留の確率契約

語彙全体のteacher logitsを全token分保存すると巨大になる。初期方式はtop-64とtailの圧縮分布を利用できるが、**top-64内だけで再正規化しない**。

温度T=2を開始値とする。teacher top-kの確率は全語彙softmaxの確率を使い、`p_tail=1-sum(p_topk)`を保持する。student側も全語彙で正規化した対応token確率とtailを用いる。

```text
KL_coarse = sum_{i in teacher_topk} p_i * (log p_i - log q_i)
            + p_tail * (log p_tail - log q_tail)
```

これは圧縮分布のKLであり、全語彙KLではない。tailのゼロ、log1p、丸め、数値clampをテストする。少数の事前固定dev tokenではchunked full-vocabulary KLも計測し、圧縮目的と一致するか確認する。

**Stage 2出力：** `data_manifest.json`、split監査、teacher cache仕様、teacher cache fingerprint。testの出力はまだ開かない。

---

## 7. Stage 3：対称G128を守る初期化

### 7.1 対照

元の固定符号付きH＋AbsMeanを再利用する。既存の局所LS補正も対照として利用可能だが、新規成果とは呼ばない。

本キャンペーンの最初は回転を固定する。`rotation_seed=42`をデータseedから分離し、明示したsign/basis manifestを保存する。Pythonの非固定`hash()`を符号生成に使わない。

### 7.2 固定符号の相関付きscale補正

既存コードに同じ機能がないことを確認した場合、以下を実装する。teacherの元Linear出力`y_t`、その時点のstudent入力を対応づける。

一つの出力rowのグループ符号を`t_g`、回転後student入力を`X_g`として、`a_g = X_g @ t_g`。Aは全グループのa_gを列に並べる。

```text
min_{s >= 0} || A s - y_t ||² + ridge * ||s - s_initial||²
```

row単位・chunk単位でGramとrhsを蓄積する。非負制約付きの解法を用い、全グループの相関を保持する。特異性、zero code group、damping、finiteを検査する。独立groupごとの式や対角近似へ変えた場合は近似名を明示する。

Rを使う場合、covarianceやcross-momentも同じ基底で計算する。元基底のHessianをそのまま回転重みに使わない。teacherとstudentで入力が異なる式を採用したなら、同じ入力の式へ無断で戻さない。

本段の既定予算は少数の初期化比較のみ。局所MSEが下がるまで何十種類も探索しない。devの全モデル指標も保存する。

### 7.3 数学参照

同梱`math_audit.py`は合成データの参照である。対称G128の初期化を変更した際は、小さいgroupの全探索、非対角covariance、固定teacherを使うテストを移植する。これをGemma品質の合格証拠に使わない。

### 7.4 この段階の合格とは

形状、目的関数、勾配経路、保存契約、resource見積りが正しいことを確認する。14対象の厳しい品質ゲート通過を、全205共同学習の実装に進む絶対条件にはしない。共同適応は別仮説だからである。

**Stage 3出力：** 初期化比較、teacher式の監査、scale solverテスト、全205の明示的初期化manifest。

---

## 8. Stage 4：LR-QAT型・対称三値の全205共同学習

### 8.1 式を先に固定する

出力×入力shapeのWに対して、

```text
W_rot = W_source @ R
s0 = canonical_initial_scale_per_group
U0 = W_rot / broadcast(s0)                   # 固定。小数部分を保つ
Z = U0 + (alpha/r) * (B @ A)
T_hard = clamp(round_ties_to_even(Z), -1, +1)
W_hat_rot = broadcast(s_learned) * T_hard
out = (x @ R) @ W_hat_rot.T
```

`B:[out,r]`、`A:[r,in]`。スケールは正のparameterization（例えばlog-scale）を使う。`s0`と`s_learned`を混同しない。U0を既に丸めたTだけへ置き換えると学習初期状態が変わるので禁止する。

初期化段階で符号を変えた場合は、U0のhard forwardがその初期符号を正確に再現することをテストする。初期artifactと最初の学習forwardが違うまま比較しない。主armはAbsMeanの符号を保ちscale補正する構成から開始できる。

### 8.2 STEの契約

forwardは実際にhard三値であることを確認する。backwardには明示したstraight-through surrogateを使う。roundの微分を1と近似することと、離散関数の真の微分が1であることを混同しない。

clamp域外の勾配を止めるか、identity surrogateを使うかをconfigurationへ書き、途中で無記録に切り替えない。開始armではclampを含む通常のsurrogateを採用し、閾値近傍の割合、saturation、A/B/scaleの勾配norm、符号変更率を記録する。

hard roundに対する通常のfinite-difference gradcheckが通ると主張しない。テストはforwardの離散一致、指定surrogateの計算、finiteな勾配、学習変数への到達を確認する。

### 8.3 学習用BF16残差を推論へ持ち出さない

禁止：`Q(W)x + BAx`を最終モデルとする。  
採用：`Q(W + correction)`または上式の整数正規化空間内の補正を使い、最後はTとsにする。

量子化の中間行列BAを作る都合上、通常のLoRAと同じ省メモリになるとは限らない。量子化関数にもcheckpointingを適用し、全層のdense中間値を保持しない。U0をCPUや低精度固定小数点へ置く最適化は、初期hard符号と出力の一致テスト後にのみ行う。CPU固定基底を含むmoduleへの一括`.to(cuda)`で全U0がGPUへ移動しないよう、device placementの所有権を明確にする。downcastで変わった候補を同じ初期条件と称さない。

### 8.4 全モデルの損失

全205に学習変数を置き、native Gemmaの全モデルforwardを通して計算する。最初の目的関数は、

```text
L = T_temperature^2 * KL_coarse(teacher || student)
    + 0.1 * CE(student_logits, ground_truth_next_token)
```

を開始値とする。係数・温度は成功済み設定ではなく、事前登録する初期値である。chatは実際のloss mask、一般文はnon-pad next tokenで計算し、言語・資料種別のtoken重みを記録する。

局所hidden lossを追加する場合は別armにする。最初から複数のlossを大量に追加して原因を不明にしない。実装都合で全モデルの代わりに層1だけを学習して同名で報告しない。

凍結された中間層も入力へのbackwardは必要である。`requires_grad=False`と、その区間全体を`no_grad()`で囲んで勾配を切ることを混同しない。教師だけをno_gradにする。

### 8.5 事前登録した三つ以内の学習arm

```yaml
arms:
  - name: scale_only_global_control
    codes: frozen
    learned: all_205_group_scales
    purpose: inexpensive_global_objective_control
  - name: ternary_lrqat_rank8
    rank: 8
    alpha_over_rank: 1.0
    learned: all_205_A_B_and_group_scales
    main: true
  - name: ternary_lrqat_rank16
    rank: 16
    alpha_over_rank: 1.0
    learned: all_205_A_B_and_group_scales
    run_if: rank8_has_valid_gradients_and_hard_dev_improvement_but_plateaus
starting_optimizer:
  name: AdamW
  adapter_learning_rate: 0.0001
  scale_learning_rate: 0.00001
  weight_decay: 0.0
  gradient_clip_norm: 1.0
  optimizer_state_dtype: float32
```

Aを小さな乱数、Bをzero等で初期化し、最初のstepで到達する勾配を確認する。全変数zeroで積の両側が永久に更新されない実装を避ける。

### 8.6 hard化カリキュラム

全205のhard開始で大きく崩壊することは既知なので、主armでは次の学習専用カリキュラムを事前登録できる。

```text
W_train = (1-lambda) * W_rot + lambda * W_hat_rot
lambdaは予定学習tokenの最初の25%で0から1へ上昇
残る75%ではlambda=1を固定
```

lambda=0の時点を等価性対照に含める。lambda<1のcheckpointは**一切成功候補にしない**。チェックポイントの評価時にhard化しても、元の学習masterをin-placeで変化させない。学習再開用状態とhard評価用snapshotを分ける。

異なるrampを結果を見ながら無期限に探索しない。直接hard開始と比較した場合は別recipeとカウントし、予算に含める。最終snapshotにはlambda混合を残さない。

### 8.7 メモリ・時間・保存

- 最初に8更新以下のsmokeで、full205 forward/backward、勾配、peak VRAM、1更新の実時間を測る。
- decoderとquantizerのcheckpointingを使う。必要なら`use_reentrant=False`等を検証するが、Gemmaの共有K/Vの正しさが優先。
- 教師を同時常駐させない。FP32 master、quantized BF16コピー、全層BA、Adam状態が同時に載るような設計を避ける。
- GPU総量だけでなく実際の空きVRAMを取得し、OS・他アプリ用の余裕を残す。OOM後はcache解放・checkpoint保存・原因を報告し、無限再起動しない。
- 毎回の全205 U0複製やdense R構築を禁止する。FWHT/構造化演算、read-only CPU基底、bounded cacheを優先する。
- optimizer、scheduler、RNG、data cursor、処理token数、lambda、best checkpoint、basis hashを保存する。中断再開の小テストを行う。
- 元sourceや既存artifactは一切上書きしない。runごとに新しいディレクトリとatomic saveを使う。

**既定の計画上限：** smokeは8更新以下、pilotは約2^20処理non-pad token、campaign全体は2^23処理token以内を開始案とする。これは成功に必要十分なtoken数ではない。複数arm・seedの累計を含め、実行前に実測から所要時間とdiskを見積もる。ユーザーが別予算を指定したらその範囲に従う。未承認の時間・資源へ拡大せず、予算不足はcheckpointと必要追加量を報告する。

無制限ループで合格を待ち続けず、登録した仮説と計画内で最大限実行する。

---

## 9. Stage 5：checkpointの選択と保存

新devで選択する。train loss、局所MSE、top-64 KLの一つだけでbestを決めない。以下を記録する。

- EN/JAのteacher-forced NLL、hardモデルのPPL
- devの指示正答率・collapse
- 圧縮KL、少数tokenの全語彙KL、next-token一致
- 層別出力差、共有K/Vの差、最終hidden差（診断指標）
- 符号変更率、zero fraction、scale分布、閾値距離
- 学習用lambda、保存時lambda=1の検証

主候補は全205がhard状態で、devに改善が見られるものから選ぶ。v4/v5で都合の良い回答が出るまでcheckpointを総当たりしない。v4/v5回帰評価を行った回数と、その結果が意思決定へ与えた影響を記録する。

保存物には全205の完全なname set、shape、G128、code、FP32 scale、明示的basis/signs、量子化方式、元source/interface、実行protocol、hashを含める。学習用masterやA/Bを読めなくても評価できる研究bundleを作る。

研究artifactのint8符号、scale、BF16キャッシュの容量を、それぞれ分けて報告する。2bit packing後の理論値を現在のファイルサイズにしない。native packed kernelの実装は本段の主目標にしない。

**必須監査：**

```text
actual_target_names == frozen_canonical_205_names
all_codes_in_set(-1,0,+1)
all_scales_finite_and_nonnegative
all_group_sizes == 128
no_nonternary_target_projection
no_runtime_low_rank_adapter
no_runtime_float_residual
no_shift_in_main_arm
no_lambda_mixture_in_final_forward
no_teacher_hidden_or_kv_injection
training_hard_codes == exported_codes
training_hard_scales == exported_scales
fresh_reload_reconstruction_matches_saved_contract
```

FP32→FP16 scale変更、CPU再量子化などで再生成せず、GPUで確定したcanonical符号とscaleをそのまま保存する。圧縮やpackを追加した場合は完全なround tripを検証する。

---

## 10. Stage 6：品質を実証する

### 10.1 固定回帰条件

既存比較はBF16、eager、PPL窓128、stride64、thinking=false、do_sample=false、num_beams=1、max_new_tokens=64、指定deviceで統一する。採点前にsource・interface・dataset・protocol・research execution fingerprintを照合する。

LLM judge、回答の後処理・部分一致、sampling条件の変更で元のexact matchを置き換えない。別の診断指標は追加できるが、固定合否を救済するために使わない。

### 10.2 fresh process

保存bundleを別プロセスで読み、元teacherとは分離する。final評価ではA/B、U0、optimizerをロードしない。再構成済みBF16で計算してよいが、code/scaleから導出できることを証明する。

可能なら各候補を3回のfresh processで測り、全回のゲートを示す。失敗回を平均で消さず、全回を表に載せる。再現性が不十分なら`UNSTABLE`を併記する。

### 10.3 独立した最終test

最終recipe、候補hash、学習seed群、評価回数を固定してから、新final_testを一度のcampaignで開く。推奨の学習seedは42/43/44であり、回転seedと分離する。greedy生成のseed変更だけを、3つの独立学習再現と数えない。

複数seedを予算内で実行できない場合は、その受入条件を未達と記録し、完成扱いにしない。testを見て修正した場合、次回は同じtestを未開封と呼べない。

品質合格は§1.3の全条件を満たした実測に限定する。一般知能・長文・画像・音声・native速度・全パラメータ三値の成功とは主張しない。

---

## 11. 失敗時の分岐：結果を隠さず、次の情報を残す

| 状態 | 必須の処理 |
|---|---|
| 前量子化の全体等価性が崩れる | hook、basis、mask、共有K/V、precisionを診断。品質訓練でバグを覆い隠さない |
| 学習forwardとreloadが一致しない | canonical quantizer、dtype、scope、exportを修正。旧候補を昇格しない |
| lossがNaN/OOM | 状態保存、原因、再発防止。別dtypeへの無記録変更をしない |
| codesが変化しない | fractional U0、surrogate、saturation、勾配、閾値距離を測る。変更ゼロを成功と呼ばない |
| softだけ良い | hard checkpointが改善するまで成功判定しない。hardギャップを明記 |
| train改善/dev悪化 | 過適合として不採用。devを学習に混ぜない |
| proxy改善/品質不合格 | その不一致を報告。proxyだけで採用しない |
| rank8有効だが停滞 | 登録済みrank16を検討。無制限rank・LR探索をしない |
| 全205品質が不合格 | 28/31の部分合格を最終成果にすり替えない |
| 最終test不合格 | `NOT_ACCEPTED`。同じtestで再選抜を続けない |
| 予算上限 | checkpoint、未達条件、次に必要な計算と仮説を報告 |

この計画で全205が合格しなかった場合、非対称三値、G64/G32、学習回転、より自由なmaster QAT、norm学習などを検討してよいが、**未承認の仕様変更を勝手に実行しない**。とくにshiftやBF16補正を追加して同じ純粋対称三値の結果だと呼ぶことは禁止する。

---

## 12. 実装・成果物の期待

実ファイル構成はAGENTSと既存architectureへ合わせる。以下は**提案名**であり、現在存在するコマンドだと仮定しない。

```text
src/openternary/research/global_ternary/
  contracts.py              # 名前集合、三値、G128、basis、成功条件
  rotated_linear.py         # 固定Rとcanonical hard forward
  metric_scale_fit.py       # 固定符号・相関付きscale補正
  lrqat_linear.py           # 丸め内側の低ランク学習
  teacher_cache.py          # top-k+tail、source/data identity
  trainer.py                # global forward、checkpoint、token budget
  artifacts.py              # code/scale/basisだけのreload契約
scripts/
  audit_gemma4_global_ternary.py
  train_gemma4_global_ternary.py
  evaluate_gemma4_global_ternary.py
tests/
  test_global_ternary_math.py
  test_global_ternary_artifacts.py
  test_global_ternary_data_contract.py
  test_global_ternary_shared_kv.py
```

無理にこのdirectory名へ既存コードを移動しない。研究機能をproduction CLIの既存挙動へ無断で混ぜない。新CLIフラグは実装・テスト後にのみ使用例として示す。未実装フラグが動いたことにしない。

最終run directoryには最低限、次を残す。

```text
frozen_plan.json
preflight.json
existing_objectives_audit.md
math_and_runtime_tests.json
data_manifest.json
teacher_cache_manifest.json
training_metrics.jsonl
resource_summary.json
candidate_manifest.json
candidate_codes_scales.safetensors
rotation_manifest.json
fresh_reload_reports/
quality_regression_reports/
sealed_test_status.json
FINAL_REPORT.ja.md
```

受入JSONは、単一の`accepted: true`で意味を曖昧にしない。

```json
{
  "implementation_tests_passed": false,
  "canonical_205_covered": false,
  "strict_symmetric_ternary_verified": false,
  "artifact_reload_verified": false,
  "frozen_regression_gate_passed": false,
  "fresh_final_test_passed": false,
  "multiple_training_seeds_verified": false,
  "runtime_type": "bf16_fake_quant_with_input_rotation",
  "native_packed_inference": false,
  "all_model_parameters_ternary": false,
  "scientific_acceptance": false,
  "terminal_status": "NOT_RUN"
}
```

実測に従って各項目を更新する。下位項目の成功から上位項目を推測してtrueにしない。全工程を実行し終えたことと、科学的に合格したことを区別する。

---

## 13. 最終報告の形式

`FINAL_REPORT.ja.md`は前提知識のない人にも読めるよう、最初に以下を明示する。

> 対象：固定Gemma4 QAT-unquantizedソース、正準205投影。  
> 達成：実際に確認した項目。  
> 未達：品質、test、再現性、runtimeのうち残る項目。  
> 主結論：成功／未受入／実装・資源でblocked。理由を一文で。

続けて、変更したコード、既存案との違い、固定した条件、各armのtrain/dev/旧v4/旧v5/新test、raw指示回答変化、全ターゲットとbit会計、各段のVRAM・RAM・disk・実時間、保存先・hash、失敗原因の確定事項と仮説を示す。

必ず次を区別する。

- 参照論文が実証したこと
- 今回の独自適応・設計
- 合成データの数学テスト
- 実際にこのGemmaで測った結果
- 未実行で予測できない結果

**「理論上必ず成功」「次で100%」「Bonsaiと同じだから合格」は使用しない。** 成功した場合は、固定ゲートの生データとreloadで示す。成功していない場合も、作業を投げ出した曖昧な説明ではなく、完了した実験・未達条件・残る検証を具体的に報告する。

---

## 14. 実装前に読む一次資料

### 直接の主参考

- LR-QAT（式4–8：低ランク変数がroundの内側。今回の三値化は独自適応）  
  https://arxiv.org/html/2406.06385v2
- GPTAQ（固定FP教師出力へ合わせる校正）  
  https://proceedings.mlr.press/v267/li25dn.html
- ResComp（補正途中の重みで教師をすり替えない目的）  
  https://arxiv.org/html/2604.07955v1
- TWLA（shiftを含むE2M-ATQ、KOTMS、活性化混合精度を区別）  
  https://arxiv.org/html/2606.13054v2
- EfficientQAT（block段階と全モデルscale段階の分離）  
  https://arxiv.org/html/2407.11062v2

### 条件を混同しないための参考

- PT²-LLM  
  https://arxiv.org/html/2510.03267v2
- ParetoQ  
  https://arxiv.org/abs/2502.02631
- TernaryLLM  
  https://arxiv.org/abs/2406.07177
- Qwen3-4BへのTWLA系適用と品質・容量・速度の分離  
  https://arxiv.org/abs/2609.01962
- Bonsai公式の形式・runtime契約（公開形式≠完全な訓練レシピ）  
  https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md
- Bonsai独立解析の再現性監査（過去の好結果を無条件で信じない）  
  https://github.com/sky-is-green/bonsai2-ternary-forensics/blob/main/docs/REPRODUCIBILITY-AUDIT.md
- Gemma4実装の共有K/V  
  https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/gemma4/modeling_gemma4.py

他者コードを参照・移植する場合は実際のcommitとlicenseを確認する。論文名だけを関数名へ付けて再現済みと称しない。未取得の論文やローカルにないartifactを読んだことにしない。

---

## 最初に行うこと

実行の明示依頼があるなら、Stage 0の読み取りを行い、既存の目的関数とruntime契約を確認する。次にStage 1を実装・検証し、実測可能なGPU・メモリ・データ条件でStage 2以降へ進む。成功は、**205個・hard三値・保存再読込・元の品質ゲート・独立評価**が揃った結果だけで宣言する。
