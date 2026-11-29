# Gemma 4 全205三値化：研究レポートと次の実験指示書

2026-09-26。まず研究結果、続いてCodex向け実行計画を収録。Gemma実機品質の合格保証ではありません。

---

# OpenTernary / Gemma 4：回転の次に何を変えるべきか

**調査基準日：2026-09-26（日本時間）**  
**対象：固定Gemma 4 E2B QAT-unquantizedソースの正準205投影、G128、対称hard ternary**  
**結論：次の品質合格の保証ではなく、一次資料と最新診断から構成した次の検証計画。**

## 0. 判断の要約

次の主実験として提案するのは、**回転を必須にしないCAT-Q型の三値化を、既存campaignとは別の実験IDで試すこと**である。具体的には、三値の割当中心・再構成倍率・閾値、量子化の内側の低ランク補正、soft→hardの移行、重なりを持つ複数層の出力再構成を組み合わせる。その後、元のBF16モデル自身の回答を含む、分離済みの英日校正データでモデル全体を調整する。

これは「CAT-Qを入れればGemmaで必ず通る」という結論ではない。CAT-Qの公開結果は別モデル・別評価であり、公開trainerも未提供である。今回得られた強い根拠は、**回転以外にも、現在の最終保存条件を維持したまま試せる具体的な設計が存在し、その配布モデルの符号化処理まで確認できた**ことにある。[S1–S6]

以前の共同学習方式も、hard-only学習を完了していないため反証されていない。旧checkpointを保全し、新方式を「旧障害の解決」と偽装しない。新方式自身のforward・backward・1更新・中断再開の検査が通ってから品質実験へ進む。[G1:§6.4]

### 現時点で確定していないこと

- Gemma 4の205/205 hard保存物が、英語/日本語PPL各2%以内・指示2ポイント以内・collapseゼロ・正のcompositeを同時に満たせるという実測。
- rank 8の不足、校正分布、回転、QAT由来ソースの性質のうち、どれが品質崩壊の支配的原因か。
- 最新の未追跡trainerおよびDIAGNOSIS_REPORT全文の実装監査。今回の添付は説明書であり、それらの本体ではない。

「次に必ず成功」と言える情報は、今回の調査では得られていない。以下では、成功と呼ぶ条件を変えず、失敗時にも原因を区別できる実験へ落とし込む。

## 1. 添付説明書から確認できる現在地

最新版と直前版を全文比較したところ、実質的な追加は§6.4末尾の診断段落だった。新しい205品質合格や学習再開は報告されていない。差分は `guide_changes.diff` に保存した。

| 項目 | 説明書が支持する事実 |
|---|---|
| 最大の部分候補 | 保存・再読込した28/205。残る177投影はBF16 |
| 全205の短期候補 | scale-only 2更新とrank 8 8更新は、新devで指示0%、collapse 63/64 |
| 長いpilot | 1,216更新、191,498 non-pad token、lambda約0.73、hard-only更新0回 |
| 1,216更新のhard品質 | まだ評価していない |
| 最終test | access_count 0、封印中 |
| 最新の診断 | 同一checkpoint等でも、全モデルtrain経路のFP32固定重み回転・入力回転が最初に異なる |
| 一致したもの | その診断でhard再構成重みとscaleは一致 |
| 不一致 | BF16実効重み297要素、layer 0 q_proj出力426要素 |
| FP64診断 | 5回でforwardは一致したが、1回で勾配・更新後パラメータが不一致 |

出典：[G1:§6.2–6.4、§8]。数値は報告の転記で、こちらのGemma再実行ではない。

### 1.1 今回は「丸めで三値符号が変わった」とは言えない

前回はその可能性も候補だった。しかし新しい診断ではhard再構成とscaleが一致している。今回観測された差は、その前後にある連続値の計算とBF16実効重みである。丸め境界を調べる価値は残るが、**既に否定的な観測がある説明を、確定原因として繰り返さない**。

また、孤立したbasis probeの一致は、全モデル学習経路で毎回一致することの証明ではなかった。forward一致だけでもbackward・更新一致は証明されない。[G1:§6.4]

### 1.2 これは共同学習を最後まで試した失敗ではない

lambda約0.73は学習の混合係数であり、205投影の73%が品質合格した意味ではない。長いpilotはhard-onlyの適応段階へ到達していない。短期8更新の失敗を、1,216更新後や収束後の方式全体の失敗と同一視できない。

一方、これまでの失敗も有効な証拠である。単純AbsMean、固定H1024、独立block再構成、局所損失の改善だけでは所定の品質に届かなかった。回転幅だけを延々と探索する優先度は下げる。[G1:§6]

## 2. 固定しておく研究条件

ソース：`google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`。

35層の正準205投影は、層0–14の各7投影と層15–34の各5投影で構成される。embedding、LM head、norm、PLE/per-layer、vision、audioは対象外である。205投影は全パラメータの約35.9605%という記録であり、205/205成功も「モデルの全パラメータが三値」を意味しない。[G1:§2]

最終表現の主経路は次を守る。

\[
\widehat W_g=s_g T_g,\qquad T_g\in\{-1,0,+1\}^{128}.
\]

回転を使う比較枝では、必要な回転を明示して保存する。回転なし枝ではその情報・演算は不要になる。いずれも推論時のBF16残差、隠れたLoRA、group offset、混合ビットによる対象除外を加えて「同じ成功」と呼ばない。

**スケールのFP16化も別条件。** 既存のFP32 scaleを勝手にFP16へ変えて保存同一性を要求しない。2bit符号＋G128のFP32 scaleなら、対象重み部分の公称収納量は2.25 bits/weightであり、FP16 scaleなら2.125 bits/weightになる。回転・メタデータ・対象外重みは別途必要。この計算は実VRAM・速度の実測ではない。

## 3. Bonsaiをどう読み直すべきか

公式形式文書は、Bonsai 2が回転基底で重みを保存し、対応する入力変換をruntimeに要求することを説明している。PTQ1_0とPQ2_0の違いは保存・実行形式の話である。[S10]

**公開された保存仕様は、高品質な重みを作る完全な学習レシピではない。** H1024を適用し、AbsMeanで丸めただけの別モデルが同等になるとは導けない。今回、Bonsai 2白書PDFの公開先は確認したが本文取得に失敗したため、白書全文の直接確認は今回の根拠に含めていない。

また、Bonsaiの総合的な「保持率」と、OpenTernaryの各言語PPL・指示・compositeの同時ゲートは別物である。98%等の宣伝上の集計値を、そのままPPL悪化2%以内の保証へ翻訳してはいけない。

CAT-Qの配布がBonsaiの三値カーネルを利用することも、両者の学習方法が同じという意味ではない。[S1、S10]

## 4. 今回の最重要発見：CAT-Qには既存条件と両立する三値化経路がある

### 4.1 論文の主眼と、今回に役立つ部分

CAT-Qは、三値の割当を決める中心・倍率・閾値を学習し、連続的な代理関数からhardな符号へ移行しながら、複数層の出力を合わせる方法である。最終的には中心を重みへ足し戻さず、スケールと三符号だけにする。[S2]

学習用の補正後重みをVとすると、概念的には

\[
z_g=(V_g-\mu_g)/\alpha_g,\qquad
T_{g,i}=\begin{cases}+1&z_{g,i}>\Delta_g\\0&|z_{g,i}|\leq\Delta_g\\-1&z_{g,i}<-\Delta_g\end{cases},
\quad \widehat W_g=\alpha_g T_g.
\]

**中心muは符号を選ぶために使い、最終再構成には加えない。** 公開exporterは、中心を足し戻す設定ならscale×ternaryへ表せないとして拒否する。これは単なる解釈ではなくコードで確認できた。[S3、S5]

このため、学習自由度を増やしても最終的な三値表現を変えない設計が可能である。これは既存の最終契約を保った改善候補として重要。

### 4.2 公開設定にはrank 64の補正もある

BitTernのcommit `5a8fcd4f7e0366554b732d300a37e6ea467c3c35` のQwen3-1.7B設定を確認した。主な値は以下。

| 公開設定項目 | 値 |
|---|---:|
| group_size | 128 |
| learnable_scale / mu / round | 全てtrue |
| shift_mu / drop_quant_mu | 両方true |
| r / lora_quant | 64 / true |
| num_layer / sliding_layer | 4 / 2 |
| epochs / nsamples | 60 / 512 |
| progressive_ratio | 0.8 |
| loss_function | huber |
| use_scaling | false |
| batch_size | 9 |
| lora_lr / learnable_factor_lr | 0.0003 / 0.0015 |

出典：[S4]。これらは**Qwen3-1.7B配布設定**であって、Gemma用に検証済みの値ではない。論文付録の一般設定はbatch 3・学習率0.001などで、公開設定と同一ではない。どちらを使用したかをrun manifestに分けて残す。

公開wrapperは、`V=W+B@A×scaling`を作ってから量子化している。exporterもその順序で符号を取り出す。LoRAを推論で加算し続ける方式ではない。[S6、S5]

**新しい比較案は「rank 8を64に増やすだけ」ではない。** 量子化規則、soft/hard学習、複数層の調整と同時に違う。効果を区別するため同予算の小さな比較を置く。

### 4.3 trainerは未公開。完全な公式再現とは呼ばない

公式READMEは、公開物がcheckpoint・inference・evaluation・deploymentであり、training codeは別途公開予定と明記する。[S1]

したがって、今すぐできるのは、公開コードでforward/export契約を確認し、論文とSliderQuantの公開学習基盤を参考に**CAT-Q-inspiredなGemma実験**を実装すること。新しいtrainerの勾配、hard段階、window境界、Gemmaの共有K/Vには独自検証が必要である。[S12]

**実装上の重要な注意：** 公開LoRA wrapperはcheckpointを復元するためのものなので、A/Bの初期bufferが両方ゼロ、`requires_grad=False`になっている。これを新規学習の初期化へそのままコピーしない。[S6]

`V=W+BA`でA=B=0なら、損失がVに対して勾配を持ってもA/Bの両勾配はゼロになる。新規学習では例えばAをseed付きでランダム初期化しBをゼロにする。一方、既存checkpoint復元時には保存値を変更しない。これは一般的な初期化検査で、未取得の現行trainerにそのバグがあるという診断ではない。同梱CPUテストでもこの違いを確認した。

### 4.4 soft→hardは「BF16を混ぜる」だけとは異なる

現campaignのlambdaによるBF16との補間は、高精度側の支えを徐々に取り除く仕組みだった。CAT-QやHestiaが扱う連続化は、**離散符号を選ぶ関数自体の微分の形を変える**。同じ「徐々に三値へ」という説明でも最適化の経路は違う。[S2、S8]

CAT-Qの式は、閾値ちょうどの極限に注意が必要である。同梱テストでは正の閾値でsoft関数の極限が0.5、明示的なhard規則が0になることを確認した。したがって「十分sharpなら完全に同じ」とみなさず、hard切替、境界規則、保存時の再構成を明示する。

原論文のhard段階の勾配説明から、未公開trainerと完全一致する実装は特定できない。例えばhard-forward/soft-backwardを使う場合は、**こちらの独自仕様として名前と式を固定**する。hard丸めに通常の数値微分gradcheckが通ると偽ってはならない。

## 5. CAT-Qも万能ではない：ScaleQ-1.58が示す校正分布の問題

ScaleQ-1.58は、量子化する元モデル自身が生成した推論・回答を校正文脈へ含めるAYOTを提案している。Qwen3-4B・同じ4M校正tokenの実験で、分野別QAだけの5タスク平均17.43%、より強い別モデルの生成を使う場合20.06%に対し、対象モデル自身の生成を使うと45.60%だった。一方、元のBF16からの低下は依然大きい。例えばMath-500は96.8%から58.4%。[S7]

ここから得る実務上の仮説は、**データ量だけでなく、どのモデルのどの振る舞いを再現させる文脈かが重要**ということ。Gemmaに同じ差が出るとまでは言えない。

### 5.1 今のGemmaへは、そのまま長いCoTを持ち込まない

今回の評価は`thinking=false`、greedy、max_new_tokens 64の指示ケースを含む。新しい本番設定に勝手に変えない。[G1:§5]

提案する適応は、train側の分離済み英語・日本語promptに、**固定BF16ソース自身の回答・終了token・書式**を対応づけること。一般文も残してPPLへの適合を保つ。ユーザーの評価ケースを言い換えて校正に入れたり、dev/test正答を学習に混ぜたりしない。

現在の報告には教師logit cacheがある。しかし、**教師logitを保存していること**と、**教師が実際に生成した回答列を学習時の文脈として使うこと**は別。すでに後者が実装されていれば重複作成しない。cache本体・builderで確認する。[G1:§6.4]

これはAYOTの非thinking・英日指示向けの適応仮説であり、原論文の完全再現ではない。教師の回答は必ずしも正解ではないため、truthの代わりではなくbehaviorの教師と位置づける。

## 6. 回転以上に検討すべき要素の整理

| 要素 | 外部根拠 | 今回での扱い |
|---|---|---|
| 割当中心・倍率・閾値の共同調整 | CAT-Qの式とexporter | 最終alpha×tritを保つ主候補 |
| 量子化内の低ランク補正 | CAT-Q公開wrapper、LR-QAT | rank 8/32/64を資源と同予算で比較。推論残差にしない |
| soft→hardの明示的な学習 | CAT-Q、Hestia | lambda補間と区別。hard-onlyで評価・調整する時間を必ず確保 |
| 複数層を重ねて調整 | CAT-Q、SliderQuant | 単独block MSEを最終目的にしない。後で全モデルを確認 |
| 対象モデル自身の回答文脈 | ScaleQ-1.58 | 現行thinking=false・英日プロトコルへ適応 |
| 感度に応じた硬化時期 | Hestia | 均一のsoft/hard比較で問題が出た後の候補。最初からHessian計算を全部足さない |
| attention関係の蒸留 | BitNet Distillation | 残る誤差がattentionに局在した場合に限定。norm追加は別条件 |
| 回転の形式 | Bonsai、TWLA | 有効な道具だが必要十分条件ではない。今は新方式の主役にしない |

Hestiaは対称G128の三値モデルを連続緩和と感度別の温度で学習し、Llama3.2-1Bで5タスク平均54.7%対BF16 55.8%を報告した。ただし10B tokenの条件で、3Bでも差が残る。Hessian部分の除去による低下は1Bで0.7ポイント、3Bで0.2ポイントであり、この実験では「感度計算だけが大部分を解決」したわけではない。[S8]

ParetoQも低bitでより大きい表現変更を観測したが、その学習量がGemmaの必要最低量だとは言えない。CAT-Q型の少量校正経路と、長いQATの経路を混同しない。[S9]

### 6.1 rank 8の評価で避けたい誤解

`rank(BA) <= r`でも、**量子化後の符号差がrank r以下とは限らない**。丸めは非線形だからである。同梱の3×3反例では、rank 1の連続補正がrank 3の符号差を作る。従ってrank 8を数学的に不可能と断言できない。

逆に、境界を動かす自由度や勾配が不足している可能性はある。低ランクのrank、変化した符号比率、閾値からの距離、zero割合、各変数の勾配・更新量を測る。また最新版の「重みの小数部分とrank 8」の記述だけでは、全trainable変数の自由度は特定できない。registry監査が先である。

### 6.2 別方式を同じ成功にすり替えない

TWLAの非対称な再構成、推論時の追加biasやSubLN、複数三値行列の和、sparse BF16残差、小さいgroupへの変更は研究として有益な場合がある。しかし、現在の固定した205・G128・単一対称三値の条件と同一ではない。[S15、S16]

主実験で不合格なら不合格として記録し、拡張方式には別recipe名と容量計算を与える。

## 7. データ量の数字は「種類」をそろえて読む

現在の191,498は処理したnon-pad tokenの記録であり、unique token数や反復回数、全ての教師計算を含む総計ではない。CAT-Qの「512 samples」は、論文条件なら512×2048≒104.9万の校正文脈token。さらに60 epochsなので、各windowに全sampleを毎epoch提示するなら約6,291万token提示に相当し、windowの重なりや教師計算はさらに別途数える。[G1:§6.4、S2]

したがって、以下を別々に記録する。

- 文書数・unique token数・sequence長。
- 各windowで実際にforward/backwardへ渡したnon-pad token数。
- hard-onlyで処理したtoken数。
- teacher生成・teacher forward・student forward/backward・再計算の時間。

この違いは「必ず6,291万や10Bが必要」という主張ではない。現在の8更新やhard-only 0回を、既存論文の収束済み結果と同じ条件とみなせないという意味。

## 8. 現行蒸留損失で確かめたいこと

現在のtop-64＋tail KLは、tailを無視するより情報を残す。しかしtail内部の分布は1個の合計確率へ潰れる。[G1:§6.4]

これは数学的に、

\[
D_{KL}(p\|q)=D_{KL}(p_{coarse}\|q_{coarse})+p_{tail}D_{KL}(p(\cdot|tail)\|q(\cdot|tail))
\]

と分けられる。従ってcoarse KLが改善しても、末尾の条件付きKLが増える場合がある。同梱の合成例ではcoarse KLが0でもfull KLは1.39215 natsになった。

**今回それが品質崩壊の原因だと証明したわけではない。** 次の安価な監査を行う。

1. 英日別・prompt/answer別・温度2で、top-64が教師確率質量の何割を占めるかを測る。
2. 少量のprobeだけfull-vocabulary KLをchunk計算し、coarseとの差を記録する。
3. cacheのtemperature、logsumexp、shifted labels、padding mask、chat template、EOSを照合する。
4. 大きい差が確認された場合だけ、Kの拡大またはchunked full KLを追加する。

全文語彙logitを全データ分保存すると容量が増えるので、最初から巨大cacheを作る提案ではない。局所lossを全て捨てるのでもなく、何を測れていないかを補う。

### 8.1 元のBF16対照の健全性も、短く独立検査する

説明書のBF16 PPLは新devで英語949.5917、日本語1769.8869である。[G1:§6.4] 数値が大きいだけで教師や評価が壊れているとは断定できず、別tokenizerの論文PPLとも直接比較できない。ただし、少量の固定train-held文書で、label shift、BOS、window境界、重複採点、softcapや出力logitの取り方を独立したCE計算と照合する価値はある。バグが判明した場合は新しい評価versionとBF16対照で全候補を再測定し、旧結果を同じ表へ混ぜない。検証なしにソースモデルやゲートを変更しない。

## 9. Gemmaの共有K/Vを無視したwindow移植をしない

公式TransformersのGemma 4実装では、後半の共有層が、先行層で作られた`shared_kv_states`を参照する。通常のdecode cacheと同じものではない。[S14]

このため、隣接4層を切り出すだけでは、Qwen向けwindowの前提が成立しない可能性がある。必要なのは**依存関係を閉じたwindow実行**である。

- K/Vを作る層と消費する層の対応を実configから列挙する。層番号を思い込みで固定しない。
- window外のproducerが凍結されている間だけ、その出力をcacheできる。
- producerの重みが変わったら、該当するstudent cacheを失効させる。
- teacherは元モデルのK/V、studentはstudentのK/Vを用いる。teacher K/Vをstudentへ渡したままhard品質を測らない。
- PLE、位置、mask、sliding/full attention種別、正規化と残差経路を保つ。
- 最終的にはcache注入なしの通常full-model forwardで保存物を測る。

window再構成は初期化・局所安定化の工程にとどめ、全205がhardの状態でmodel-level devを通すことを省略しない。

## 10. Runtime問題はどう扱うか

### 10.1 旧Cayley campaignは保全し、固定演算の再計算を減らす

tracked `apply_block_rotation`は、reshape後の密行列積を使っている。[S11]

旧経路を直すなら、固定ソースと固定Rから得る`W0R`を、規定したdtype・deviceで一度だけ材料化しhash化する候補がある。固定値を毎forward再計算する必要はない。ただし、入力回転と逆伝播の非同一性はこれだけでは消えない。

FP64でforwardがそろってもbackwardが異なったという最新結果を尊重する。勾配の最初の差を、回転の随伴演算、重み勾配のreduction、共有経路からの加算、低ランク変数、optimizer更新まで追う。PyTorchの決定論設定単独はアプリ全体の再現性を保証しない。rocBLASにもstream・版・atomicsの条件があるが、実際の呼出先がrocBLASかhipBLASLt等かを確認せず環境変数だけで解決と断定しない。[S13]

### 10.2 新しい主枝では回転を必要条件にしない

提案するCAT-Q-inspired no-rotation枝は、新しいrecipeとして元のBF16から開始する。これなら不一致が特定された追加のCayley入力回転・固定重み回転を、計算グラフから外せる。

**回転を外したから学習が決定論的になるという保証ではない。** `B@A`、通常のLinear、勾配蓄積には演算が残る。新枝も同一状態からの1更新・中断再開を検査する。旧checkpointをRなしで解釈し直したり、旧ゲートをPASSに書き換えたりしない。

旧キャンペーンの停止指示を解除する提案ではなく、研究実行の明示許可を受けた場合の別枝の設計である。

### 10.3 回転モデルを検査する補助的な数学参照

\[
(xR)W_{q,R}^{T}=x(W_{q,R}R^T)^T
\]

より、符号・scale・Rからoriginal basisへ戻した重みを用いるreference forwardを作れる。これならonlineの入力回転を避けて差を調べられる。FP64の合成テストではforward最大誤差3.55e-15、勾配6.66e-16だった。

ただしBF16では丸め順序が変わる。これは**別のfake-quant実行プロトコル**であり、元のruntimeのbitwise修復ではない。native packedでもない。学習中の量子化重みが変わるなら、対応する重み再構成と勾配も更新する。

## 11. 推奨する次の一手：比較可能な一つのcampaign

作業名の例：**T3-G128-NoRotation-LMST**。CAT-Q公式再現とは呼ばない。

### Phase A：契約と実行の健全性

元ソース・205対象・ゲート・seed・データ・既存停止状態を固定する。CAT-Q公開コードはinference/export契約の参照に使い、未知のcheckpointやsetupを無断実行しない。小さいfixtureで中心をexportしないこと、hard符号の範囲、保存同一性、soft勾配を検査する。

quantizationを無効にしたwrapperが元のBF16に一致することを確認。その後、新しいno-rotation経路で同一checkpoint/入力/optimizer/RNGから独立プロセスのforward・backward・1更新を比較し、連続10更新と5+保存再開5更新も比較する。未合格なら長いpilotへ進まない。

### Phase B：少数windowで改善要素を比較

同じno-rotation・同じデータ・同じ処理token予算で、最低限次を比較する。

| 枝 | 目的 |
|---|---|
| AbsMean＋現在と同等のrank 8補正 | 新runtime上の対照 |
| 学習中心/倍率/閾値＋soft→hard＋rank 8 | 量子化規則と学習経路の効果 |
| 同じ方式＋rank 64（資源不足なら32を別名で） | 補正容量の効果 |

最初から回転幅・rank・loss・データを全て組み合わせた巨大gridを作らない。公開設定は候補の根拠であって、最適ハイパーパラメータの保証ではない。

windowはまず前半の隣接4層、次に実configから選んだ共有K/Vに関わる領域で試す。後者は依存関係を保ち、単純切出しで教師と違うモデルを作らない。局所誤差とhard full-model probeを両方記録するが、この工程の合格を205品質合格と呼ばない。

### Phase C：35層全域へ展開し、全205で共同調整

選んだ一つのrecipeで、重なるwindowを順に処理する。各windowの校正本文数・token数・soft/hard epoch数・cache失効を記録する。全205を保存して独立プロセスでno-rotation hardモデルを評価する。

局所lossだけ改善して全体品質が戻らない場合は、全モデルの教師KL＋CEによる調整へ進む。初期は中心・倍率・閾値を主な学習対象とし、必要なら予算内の低ランク変数も開く。hard-onlyの更新を必須とする。既存のBF16混合lambda<1の状態を完成候補にしない。

校正文脈はまず既存の監査済みデータを用いる。教師生成回答が不足していると確認したら、同程度の予算で追加のmatched-teacher calibrationを比較する。複数変更を一度に採用して効果を不明にしない。

### Phase D：固定ゲートと再実行

保存物は205個全てのhard符号とFP32 scaleだけで再構成でき、対象外の重みhashが保存される必要がある。A/B、mu、thresholdの学習変数、dense latent、BF16元対象重みを削除しても推論できることを確認する。

同じBF16/eager条件で新devを測り、少なくとも複数の新プロセスで再読込評価する。全ゲート合格後にrecipe・候補・seed群を固定し、別途定めた最終評価許可のもとで未開封testへ一度進む。最終testの結果を見て再選択したら、そのtestはもう未開封testではない。

## 12. 失敗したときに何を結論できるか

| 観測 | 次に調べること | 言ってはいけないこと |
|---|---|---|
| no-rotationでも1更新が再現しない | 通常matmul・低ランク積・backward・optimizerの実経路 | Cayleyだけが原因だった |
| smooth lossは下がるがhard切替で急落 | sharpness、閾値余裕、符号flip、hard段階の長さ、surrogate勾配 | 論文どおりだから正しいはず |
| rank 64が8より同予算で良い | 資源内で容量を維持し全モデル評価 | rank 8では原理的に不可能 |
| local改善、全体悪化 | 共有K/V、window境界、入力分布、全モデル共同調整 | 局所MSEには一切意味がない |
| PPL改善、指示だけ悪化 | 回答文脈、EOS/書式、教師生成、logit margin | PPLがいいから合格に変更 |
| 校正だけ改善、dev悪化 | データ分布、反復過多、checkpoint選択、正則化 | より長く学習すれば必ず回復 |
| 全hardが安定しても固定ゲート不合格 | 結果を保存し次の仮説を限定 | runtimeを直したので三値化成功 |

## 13. 固定ゲートは想像以上に厳密

PPLの2%上限は平均NLLの増加に直すと`ln(1.02)=0.0198026 nats/token`。さらにcompositeは正でなければならないため、全項目がわずかに悪化しただけでも不合格になる。[G1:§5]

例えば指示で1問だけ落とすと1.5625ポイント低下する。英語と日本語PPLが同じ割合で改善するという仮定では、その指示低下をcompositeで相殺するために**両言語で約0.6696%を超える改善**が必要になる。これは固定式からの計算であり、合格基準を新設・変更したものではない。

論文の5タスク平均や「保持率」が良いことと、このゲートの通過は別。最終的な確信は、実際のhard保存物をこの条件で測って得る。

## 14. 今回こちらで実行した検証

Gemma重みやROCm GPUは使用していない。環境はPython 3.13.5、PyTorch 2.10.0+cpu。独自の数式確認コードを実行した。

| 検査 | 結果 |
|---|---|
| 中心・低ランク補正を除いた符号/scale保存往復 | 再構成最大差0 |
| soft関数の小sharpnessでのidentity近似 | 最大差4.76e-11 |
| 閾値から離れた点のhard極限 | 最大差0 |
| 閾値ちょうどの例 | soft0.5とhard0の違いを確認 |
| smooth関数のautograd/数値微分 | pass |
| 回転のinverse-fold forward/gradient FP64 | 3.55e-15 / 6.66e-16 |
| coarse tail KLの反例 | coarse0、full1.39215 |
| 低ランク補正と符号差rankの反例 | rank1補正→rank3符号差 |
| LoRA初期化の勾配 | A/B両ゼロでは両勾配ゼロ。Aランダム/BゼロではBに勾配 |

`verify_mathematical_contracts.py`と`mathematical_results.json`を同梱した。**これは数式・保存契約の検査であり、Gemma品質やWindows ROCm再現性の合格証ではない。**

## 15. 調査で到達できなかった範囲

最新guideは全て読んだが、`DIAGNOSIS_REPORT.ja.md`・runtime監査JSON・未追跡trainerの本体は添付されていない。指定HEADの`src/openternary/research/global_ternary`はGitHub connectorでも404だった。今回そのコードを直接監査したとは主張しない。[G1:§8]

Bonsai 2白書PDFの本文取得には失敗した。公式の形式文書は確認した。CAT-Qの公開trainerはREADME上も未提供。Gemma向けの完全互換実装と、固定205品質ゲートの同時合格を保証する公開研究は確認できなかった。

今回の成果は、**回転不足という一因説を離れ、最終表現を維持したまま試せる量子化規則・学習経路・文脈の具体的な組合せを、実装上の制約込みで特定したこと**である。

## 16. 参照資料と取得範囲

### 提供資料

**[G1]** `OPEN_TERNARY_GUIDE.ja(2).md`（2026-09-26、全文）。SHA-256：`4144fc22d87ca991f70716939dabd9db977813c5c9889624442aae9b47376dc5`。最新診断は§6.4末尾。過去版との差分を同梱。

### 一次資料・公式コード（2026-09-26調査）

**[S1]** IntelChina-AI/BitTern, CAT-Q README。公開範囲・training未公開・モデル一覧・deploymentを確認。  
https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/README.md

**[S2]** CAT-Q, arXiv:2606.26650v1。方法、付録の校正条件、限界を確認。PDFの該当図表も確認。  
https://arxiv.org/html/2606.26650v1

**[S3]** CAT-Q quantizer。中心・scale・threshold、中心を足さない設定の実装。  
https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py

**[S4]** CAT-Q Qwen3-1.7B公開設定。r64、window4/slide2、epoch60など。  
https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-1.7b/config.yaml

**[S5]** CAT-Q ternary export。scale×tritへの一致検査、mean-offset設定拒否。  
https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py

**[S6]** CAT-Q LoRA wrapper。補正を量子化前に適用する処理。  
https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/int_linear_lora.py

**[S7]** ScaleQ-1.58 / Attend to Your Own Thoughts, arXiv:2608.01078v1。自己生成校正と元モデルから残る性能差。  
https://arxiv.org/html/2608.01078v1

**[S8]** Hestia, arXiv:2601.20745v1。連続緩和、感度別温度、10B token、主結果/ablation。PDF該当表も確認。  
https://arxiv.org/html/2601.20745v1

**[S9]** ParetoQ, arXiv:2502.02631v2。低bitでの表現変更・学習量の実験。  
https://arxiv.org/html/2502.02631v2

**[S10]** PrismML Bonsai公式形式文書。取得時blob SHA：`30f1082273855c38e8cc9baeba2d155cbc0e37e5`。  
https://github.com/PrismML-Eng/Bonsai-demo/blob/main/MODEL-FORMATS.md

**[S11]** OpenTernary tracked rotation実装。指定HEADからGitHub connectorで取得。  
https://github.com/ELRdn/OpenTernary/blob/8f47d526a62015089a42f219aaf3cd077037ddfa/src/openternary/quant/rotation.py

**[S12]** SliderQuant公式公開コード/README。学習コードがあるが、Gemma/CAT-Q trainerが完成済みとは限らない。  
https://github.com/deep-optimization/SliderQuant

**[S13]** PyTorch 2.13再現性文書、rocBLAS設計文書。実際に使用中のlibrary versionと呼出経路はローカルで別途確認する。  
https://docs.pytorch.org/docs/2.13/notes/randomness.html  
https://rocm.docs.amd.com/projects/rocBLAS/en/latest/conceptual/rocblas-design-notes.html

**[S14]** Transformers v5.17.0 Gemma 4実装。共有K/VとMLP/attention。  
https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/gemma4/modeling_gemma4.py

**[S15]** TWLA, arXiv:2606.13054v1。非対称三値・回転との組合せ。  
https://arxiv.org/html/2606.13054v1

**[S16]** BitNet Distillation, arXiv:2510.13998v1。attention関係の蒸留、追加SubLN等のモデル変更。  
https://arxiv.org/html/2510.13998v1

**[S17]** LR-QAT, arXiv:2406.06385。量子化内の低ランク補正。主な実証bit幅と今回の三値適応を区別。  
https://arxiv.org/abs/2406.06385

**[S18]** Google公式Gemmaモデル概要。QAT-unquantizedは研究・コンパイル用の半精度ソースと説明。通常`-it`との同一視はしない。  
https://ai.google.dev/gemma/docs/core

### 原因確認に必要だが今回未取得のローカル資料

- `runs/gemma4-global-t3-diagnosis-20260926-001/DIAGNOSIS_REPORT.ja.md`
- `runs/gemma4-global-t3-20260926-001/runtime_equivalence_audit.json`
- `src/openternary/research/global_ternary/`以下の実コード
- 学習checkpoint、optimizer、教師cache、token ID本文

これらの不在を、想像のコード・ログ・GPU実測で埋めない。


---

# 付録：Codexへの引継ぎ

# Codex向け：Gemma 4 全205三値化・次の検証campaign

**作成日：2026-09-26**  
**提案名：T3-G128-NoRotation-LMST / CAT-Q-inspired**  
**併読：`Research_Report.ja.md`、最新版`OPEN_TERNARY_GUIDE.ja(2).md`**

> この指示書は研究計画であり、「実行すれば品質合格する」という保証ではない。読ませただけでは停止済みジョブを再開しない。ユーザーがこの計画の実装・実験を明示依頼した場合に、以下の新campaignを実行する。毎時automationや旧pilotの再開は別の許可がない限り行わない。

## 1. 目標と禁止するすり替え

固定ソースの正準205 Linear投影全てを、**G128・scale×{-1,0,+1}**で表し、学習用状態を除いたhard保存物が固定品質ゲートを通ることを目標にする。

今回の主仮説は、回転幅の不足ではなく、**符号割当の自由度、連続緩和からhardへの移行、複数層の相互適応、校正文脈**にある。新しい主枝はR=I、すなわち追加の回転なしで開始する。これは固定Cayleyを使う旧campaignとは別recipeであり、旧不一致を直したと偽らない。

最終成功の条件は変えない。

- 英語PPLと日本語PPLは、それぞれmatched BF16の1.02倍以下。
- 指示正答率はBF16から2 percentage points以内の悪化。
- collapse=0。
- 既存composite>0。
- 205/205、元ソース・対象外重み・dtype・データ・attention実装・評価プロトコルが一致。
- 保存して別プロセスで再読込したhard-only実行で判定。

G64/G32への変更、BF16投影の取り残し、推論時LoRA、group offset、複数三値残差の和、追加norm、別モデルへの変更、評価回答の補正・正規化、閾値緩和を、この目標の達成に使わない。

## 2. 既知の状態を尊重する

### 固定ソース・環境

- ソース：`google/gemma-4-E2B-it-qat-q4_0-unquantized`
- revision：`6befbaca7398925921802abd1f277b495b78b738`
- local source：`D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized`
- repo：`D:\VibeCoding\OpenTernary`
- reference HEAD：`8f47d526a62015089a42f219aaf3cd077037ddfa`、branch `feat/calib-threshold`
- Python実行：`.venv-rocm\Scripts\python.exe`
- 報告環境：RX 9070 XT、Python3.12、torch2.13.0+rocm10.0.0、transformers5.17.0。
- source fingerprint：`54e2ebe9f8fa773600f4b7fa1b96c023f1bb90cfcf4b977e69da0b5542924402`
- interface fingerprint：`3d6026effd6655743f78d95cb9195073e622b64fe8572d734006abbf6479b664`
- 正準対象は旧rotation manifestの205キーとadapter監査で確認する。新枝はこの対象名だけを再利用し、Cayley行列を適用しない。

### 旧campaignの保持

旧pilotは`runs/gemma4-global-t3-20260926-001/`の更新1216、lambda約0.73、hard-only更新0回で停止中。`runs`はEドライブへのjunctionである。最新診断ではhard再構成/scaleは一致し、FP32固定重み回転と入力回転が最初に異なる。FP64 forward一致だけでもbackwardは未合格だった。

`AGENTS.md`、`docs/AGENTS.md`、guide、`DIAGNOSIS_REPORT.ja.md`、runtime監査JSON、旧trainerを**読み取り**して確認する。ガイドにない実装を推測で補わない。Git未追跡のコード・data・venv・既存runsを削除・上書き・自動Git追加しない。元BF16は不変。ユーザーの他のGPUサーバーを止めない。GPUジョブを二重起動しない。

旧停止marker、final_test封印、automation PAUSEDを保つ。新しいrun IDへ出力し、旧checkpointを回転なしとして解釈し直さない。

## 3. 根拠と実装範囲

参照する公開実装はIntelChina-AI/BitTernのcommit：

`5a8fcd4f7e0366554b732d300a37e6ea467c3c35`

重点的に読むファイル：

- `projects/cat-q/README.md`
- `projects/cat-q/configs/qwen3-1.7b/config.yaml`
- `projects/cat-q/quantize/quantizer.py`
- `projects/cat-q/quantize/int_linear_lora.py`
- `projects/cat-q/quantize/ternary_export.py`

READMEのとおり、公開されているのはinference/evaluation/export等であり、training codeは別途公開予定。**存在しない公式trainerを動かしたと報告しない。** CAT-Q paper、公開inference/export、SliderQuant公開基盤を参考にする独自Gemma適応として記録する。

Qwen3-1.7B公開設定はG128、r64、window4/slide2、60epochs、soft比率0.8、s0=30、center/scale/threshold全て学習、`drop_quant_mu=true`。ただしbatch、loss、学習率等は論文の一般設定と差がある。両者を混ぜて「完全再現」と呼ばない。

現行AbsMeanや既存artifact契約は保持し、新しい量子化クラス・recipe versionを追加する。既存の`quantize_groupwise`を無断で新方式へ置換しない。

## 4. Phase A：実装前の監査と資源見積り

### 4.1 コードとデータ

実際のtrainable registryを出し、現行の「重みの小数部分＋rank 8」が何を学習しているか特定する。パラメータ名、shape、dtype、requires_grad、optimizer group、状態バイト数を保存する。rank8だけだと決めつけない。

既存teacher cacheが、(a)一般文/QA上のteacher-forced logitsなのか、(b)対象教師が自ら生成したcompletionを文脈にしているのかをbuilderと本文で確認する。temperature、label shift、attention/padding mask、EOSとchat templateが一致するか、train用probeでチェックする。

少量の固定train-held文書では、BF16のPPLを独立したCE集計と照合する。label shift、BOS、window境界、token二重採点、logit処理の取り違えを検査する。PPLが大きいという理由だけで対照を無効にしない。評価バグが実証された場合はversionを分け、BF16と全候補を再測定する。

### 4.2 GPU/RAM/disk

既存プロセスと空き容量を確認してから、対象shapeによる実際の必要量を見積る。rank 64を全205へ最初から常駐させない。最初は1windowの学習変数のみをGPUへ置く。教師は別passでcacheできるが、student側の依存状態を教師に置換しない。

GPU headroom、ピークallocated/reserved、CPU RAM、disk予算をrun manifestに固定する。途中でOOMしたら勝手にモデル/bit/group/gateを変えない。batch縮小・勾配蓄積・window offload等を新しい記録付きで調整する。クラウド課金、全体の環境アップグレード、ドライバ変更は今回の範囲外。

## 5. Phase B：対称G128量子化の実装

### 5.1 基本計算

各target Linearについて、元重みW0を固定し、学習用のVを作る。

```text
V = W0 + (lora_alpha / rank) * B @ A
```

元重みの直接学習を加える場合は別ablationとし、主枝へ黙って追加しない。rank0もscale/threshold-onlyの対照として表せるようにする。

group統計・調整は公開forwardを参照する。FP32の最後の次元row-wise G128で、たとえば以下の形を仕様として固定する。

```text
mu0 = mean(V_group)
alpha0 = mean(abs(V_group - mu0)) + epsilon
mu = mu0 + delta_mu * alpha0
alpha = delta_alpha * alpha0
Delta = delta_threshold * 0.5
z = (V_group - mu) / alpha
T_hard = +1 if z > Delta else -1 if z < -Delta else 0
W_hard = alpha * T_hard
```

学習用係数の拘束・epsilon・統計のdtype・統計に勾配を流すかを明文化する。公開inferenceに合わせた初版は、sigmoid等でdelta_mu∈(-1,1)、delta_alpha>0、delta_threshold>0を保証する。統計に勾配を流す/止める選択もtraining独自仕様であり、隠さない。デフォルトは実装した連続forward全体をautogradで微分し、必要なdetachは理由を記録する。

**最終再構成にmuは足さない。** alphaも中心調整前後の順序を曖昧にしない。group全ゼロ・非有限値・tiny scale・tail shapeをテストする。対象の実shapeがG128で割り切れることを確認し、黙って別のgroupingにしない。

### 5.2 LoRA初期化の注意

公開inference wrapperのA/B両ゼロ・requires_grad=Falseは、保存された値を復元するための初期状態。新規学習へそのままコピーしない。

新規runではAをseed付きランダム、Bをゼロ等、少なくとも一方へ初回勾配が流れる初期化にする。初回Aの勾配がゼロでも、Bに勾配があればその初期化では正常。両方が恒常的にゼロなら原因を確認する。既存checkpointの再開では保存値を忠実に復元し、再ランダム化しない。

### 5.3 soft→hardの仕様

CAT-Q Eq.5を参照したsoft proxyを用いる。

```text
f(z;s,Delta) = [tanh(s*(z-Delta)) + tanh(s*(z+Delta))] / [2*tanh(s)]
```

s=0除算を避け、small-s極限とfinite値を検査する。公開paperの目安はsoft比率0.8、終点sharpness30。これを初期の提案設定として扱うが、Gemmaで最適と断定しない。

quant-disabledの初期対照はW0そのものとする。小さいsでalpha*f((V-mu)/alpha)がW0へbitwise一致すると仮定しない。中心があるため、その主張は一般には成立しない。

hard段階は明示的に分け、forwardに純粋なhard値だけを用いる。trainer未公開のため、hard段階のbackwardは独自仕様として、例えば次を採用してversionを付ける。

```python
# h is integer trits cast to the chosen float dtype.
# This expression has exactly hard forward values in eager finite arithmetic,
# with gradients provided by the declared smooth proxy.
q_used = h + (q_soft - q_soft.detach())
```

sのhard段階での扱いを固定し保存する。これはhard roundingの真の微分ではなくsurrogate。soft関数にgradcheckをかけ、hard forwardは別途符号とのexact equalityを検査する。compiler fusionを使う場合はその後に同じ検査をやり直す。

loss低下だけでhard移行完了と見なさず、hard-only update数・non-pad token数を保存する。

## 6. Phase C：新runtimeの必須検査

### 6.1 fixture

同梱`verify_mathematical_contracts.py`を参照し、production実装の同等テストを追加する。ただし同梱コードはCPU合成データのみで、Gemma/ROCm合格の代わりにはならない。

検査対象：

- 対称三値・grouping・境界・zero group。
- mu/A/B/元対象Wを保存しなくてもcodes+scaleからhard再構成できる。
- 再量子化せずに符号・scaleを保存し、別processで一致する。
- soft代理の勾配、LoRAへの勾配、固定対象外パラメータ不変。
- quant-disabled wrapperが元Linearと一致。

### 6.2 実モデル・同一状態の1更新

新no-rotation枝で、同じcheckpoint、入力、mask、optimizer、RNG、scheduler、soft/hard stageから複数のfresh processを起動し、forward/logit、loss、各grad、更新後パラメータを照合する。

訓練用dropout、非決定論的なデータ順序、未初期化buffer、共有cacheの残存、勾配蓄積の途中状態を確認する。最初はcompile、並列stream、activation checkpointingを足さない通常経路で検証する。それらを有効化したらもう一度検査する。

最低限、1更新の独立再生と、連続10更新対5更新＋保存終了＋別process5更新を確認する。既存の同一性判定を無断で緩めない。数値差の原因が残ったら、新枝も`BLOCKED_RUNTIME_EQUIVALENCE`とし、長い学習を開始しない。

### 6.3 旧Cayleyの診断は別作業

旧不一致を修復するなら、固定W0Rを一度材料化してhash化する案を検証できる。ただしそれは入力回転とbackwardの修復を意味しない。FP64 forwardだけで通過扱いにしない。

inverse-fold reference `x @ (Wq_rot @ R.T).T`は数式上の参照には使えるが、BF16の演算順序が違うため別protocol。旧checkpointの通常実行が直ったと報告しない。

## 7. Phase D：小さい比較で量子化方式とrankを分離

### 7.1 比較する3枝

同一no-rotation execution、同一calibration、同一non-pad token予算、同じ対象windowで比較する。

- A：AbsMean＋旧rank8と同等の量子化内補正。旧trainerの内容を監査して適切な対照を作る。
- B：center/scale/threshold＋soft→hard＋rank8。
- C：Bと同じでrank64。資源上不可能ならrank32を別枝名で記録し、r64と書かない。

AとBで学習変数・予算の違いを表にする。設定を途中で変えて同じ枝へ追記しない。都合の良いseedだけ採らない。

### 7.2 初期canaryの提案予算

例として、train64系列・held16系列・長さ最大256、60epoch、48soft/12hardを1windowの最初のcapacity/stability検証に使える。これはCAT-Q論文条件の再現でも、最終品質に十分な予算でもない。各枝のactual non-pad tokenとhard tokenを記録する。

最初のwindowは前半の隣接4層。次のcanaryは共有K/Vのproducer/consumerが関係する領域を実configから選ぶ。canaryごとに目的を固定し、全205の品質ゲートへ合格したとは報告しない。

測定するもの：held window出力誤差、hard full-model probe、符号変化率、zero割合、閾値margin、各学習変数のgradient/update norm、train/held gap、resources。

rankの大小から結論を先に決めない。低rank補正でも丸め後の符号差は高rankになりうる。逆に学習が止まっていればrankを増やすだけで済ませず、勾配と初期化を検査する。

## 8. Phase E：Gemmaの依存を保ったsliding-window再構成

Qwenのdecoderをそのままコピーしない。元のGemma forwardを使い、PLE、norm、residual、position、mask、attention種別と共有K/Vを維持する。

window4/slide2を初期案とし、source configで依存関係を列挙する。K/V producerがwindow外にある場合、studentのそのproducerに対応したstateを使う。教師stateをstudentへ注入して性能を作らない。producer更新時にはstate cacheを失効させる。

teacher-outputとstudent-outputを比較する入力の定義を記録する。teacher入力とquantized-upstream入力を同一視せず、同じ入力上の局所再現と、元モデルの全体挙動への再現を区別する。既存のasymmetric reconstructionがあれば再利用し、同じことを新発見と報告しない。

最後まで処理した時点で205全部をhard保存し、通常のfull-model inferenceで新devを測る。window loss低下だけを成功としない。

## 9. Phase F：校正文脈と全モデル調整

### 9.1 data ablation

既存の監査済み英日一般文/QAに加え、必要なら固定BF16ソース自身のcompletionを用いる別校正枝を作る。入力promptはtrain由来だけとし、dev/test/v4/v5本文・ID・回答を使わない。正規化hashと近似重複監査、親文書IDも追う。

ScaleQの長いCoTをそのまま採用しない。今回は`thinking=false`の生成・QA形式・EOSを保つ。対象教師の自己生成contextとteacher-forced logit cacheは別概念なので、実装済みかを確認してから追加する。

英語・日本語のtoken数、一般文/指示の割合、平均長、EOS率、教師不正解の扱いを保存する。教師出力はbehavior targetであり、正答と同一視しない。最初は一つの固定配合を用い、結果を見て無制限にデータを替えない。

### 9.2 logit teacher監査

現行のtemp2・top64＋tail KLを維持した対照を残す。温度2でのtop64 probability massを言語別・prompt/answer別に測る。小さいtrain-held probeだけchunked full-vocab KLと比較し、tail内部の情報損失を測る。

差が大きい場合に限り、K増加またはchunked full KLを新しいloss versionとして検討する。cacheを全件作り直す前にbytesを見積る。logsumexp、T^2係数、shift/mask、BOS/EOS、processor/templateをそろえる。

### 9.3 全205共同調整

window再構成後のhard候補を初期点に、モデル全体のKL＋CEでcenter/scale/thresholdを共同調整する。予算が許す場合は低ランク変数も開くが、全205分のoptimizer状態を見積ってから実行する。

hard-forwardを確保し、hard-onlyの処理tokenを明示する。局所loss、教師logit loss、PPL、指示を別々に記録し、いずれか一つの低下で合格としない。

attention誤差が支配的と分かった場合だけ、限定したlayerのrelation distillationを別ablationにする。最初から全layerへ全種類のlossを追加しない。追加SubLN等は別アーキテクチャなので主枝では使わない。

## 10. 量と停止・継続判断

「512sample」「191k token」「60epoch」を同じ単位として比較しない。少なくともunique input tokens、windowごとの反復tokens、hard-only tokens、teacher生成tokens、step、epoch、optimizer更新数、GPU時間を分離する。

最初の小canaryの予算と、その後の全window/全モデル予算は分けて固定する。論文の512×2048×60をそのまま、利用者の16GB GPUに無制限実行させない。利用可能なdisk/RAM/GPU上限を事前登録し、途中で上限に当たったらcheckpoint・計測・次の必要量を残す。

最初のcanary失敗時に自動で何十通りも探索しない。主に次を切り分ける：

- hard切替による崩壊か。
- 勾配/初期化/保存契約が壊れているか。
- local改善がmodel-levelへ移らないか。
- 校正だけ改善してdevが悪化しているか。
- PPLと指示の目的がずれているか。

失敗した段階を隠さず、さらに進める根拠と変更予定を報告する。研究が未完了なのに「完成」「成功」と書かない。

## 11. 最終hard artifact契約

主枝は回転なし。205対象の保存物は最低限以下を持つ。

- int8または検証済みpacked trit codes。
- FP32 group scales（FP16へ変更するなら別experiment）。
- shape、grouping scheme、target一覧、source/interface識別、recipe、dtype。
- canonical hash、コード差分hash、データfingerprint、実行protocol。

学習checkpointにはA/B・mu/thresholdの変数・optimizer等を保存してよいが、**deployment candidateはそれらを必要としない**。元対象のBF16行列や隠れた残差にアクセスせず、codes/scalesだけで対象重みを作れるか別processで検証する。対象外のBF16パラメータは固定ソースから正しく読み、hashを確認する。

正準205全ての`{-1,0,+1}`検査・groupスケール数・equality・再読込を実施する。int8+FP32保存はコンパクトな2bit推論の証明ではない。native packed throughputは別の実装課題。

## 12. 受入とfinal_test

旧v4/v5は開封済み。新devのmatched BF16を再測定し、既存ゲートをそのまま適用する。eager、BF16、seed42、max_length128/stride64、thinking=false、greedy、num_beams1、max_new_tokens64を保存する。変更した条件を同じ結果表へ混ぜない。

同じartifactのfresh-process再読込を複数回実施し、PPL集計・64回答token/hashを保存する。都合の良い回だけ採用しない。

final_testは、dev合格、候補/recipe/seed群の凍結、全205とartifact検証、実行の安定性が確認できるまでアクセスしない。この指示だけでfinal_testの封印を解除しない。最終評価の明示許可を受けてから実行する。test失敗後の改良に、そのtestを再び未開封の最終testとして使わない。

## 13. 必ず返す成果物

新run directoryに以下を保存する。ファイルが存在しない場合は架空のリンクを作らない。

1. `RUN_MANIFEST.json`：source、対象、実装差分、環境、予算、データ、全変数、旧停止状態。
2. `RUNTIME_CONTRACT_REPORT.json`：fixture、no-quant同一性、独立1更新、中断再開、未解決差。
3. `ABLATION_REPORT.json`：A/B/Cの条件・処理量・hard状態・loss/品質/資源。
4. `ARTIFACT_REPORT.json`：205符号・scale・対象外重み・再読込の検査。
5. `FINAL_REPORT.ja.md`：今回実行した範囲、未実行、実測、残る仮説、次に必要な証拠。

最終報告は「runtime」「モデル品質」「保存形式」「packed性能」を分け、成功した段階だけを述べる。ステータス例：`BLOCKED_RUNTIME_EQUIVALENCE`、`PILOT_ONLY`、`FAIL_QUALITY`、`PASS_DEV_ONLY`、`PASS_FINAL_FROZEN_GATE`。最後の名称は本当に全条件を満たした場合だけ。

## 14. 実行前に読む一次資料

CAT-Q論文：https://arxiv.org/html/2606.26650v1  
公式公開コード：https://github.com/IntelChina-AI/BitTern/tree/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q  
SliderQuant：https://github.com/deep-optimization/SliderQuant  
ScaleQ-1.58：https://arxiv.org/html/2608.01078v1  
Hestia：https://arxiv.org/html/2601.20745v1  
PyTorch再現性：https://docs.pytorch.org/docs/2.13/notes/randomness.html

**最後に：ここで選んでいるのは、固定条件を守った検証価値の高い経路である。成功を前提にログを書かず、実際のhard保存物・独立実行・固定ゲートを証拠に判断すること。**
