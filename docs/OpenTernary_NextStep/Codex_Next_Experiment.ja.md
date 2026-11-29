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
