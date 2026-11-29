# OpenTernary Response Repair v2 — 統合資料

作成：2026-09-27 JST。研究判断と実行指示を分けて収録。実験時間・input token上限の提案は未承認。

---

# OpenTernary：未完走のresponse repairを、判定できる実験へ直す

**作成日：2026-09-27 JST**  
**対象：固定Gemma 4 E2B QAT-unquantizedソース・正準205投影・G128対称三値**

## 0. 結論

今回の最新結果は、response repair方式の品質不合格ではない。4枝とも8更新のsmokeで止まり、selection-held、正式dev、新repair候補のhard保存には進んでいない。主な停止要因は、既存の累積時間枠と、入力token予算・回答露出目安の不整合である。[F3 §実行結果・資源停止]

全205の三値符号を保存・再構成する仕組みは既にある。未達なのは、全205を三値にしたまま固定の指示・英日PPL・collapseゲートを同時に満たすこと。したがって、次の主経路は回転や形式の総入替ではなく、**既存の安定した回転なし経路で、回答目的の共同調整を評価まで完走させること**とする。

「次の実験が必ず合格する」という経験的根拠は得られていない。本書は未完走の手法を成功扱いにも失敗扱いにもせず、予算・目的・観測を整えて検証する計画である。こちらで実行したのは後述のCPU数学検査で、Gemma本体の学習・評価ではない。

## 1. 資料の優先順位と実験を混同しない読み方

| ID | 添付資料 | 何の状態か |
|---|---|---|
| F1 | `gemma4-catq-no-rotation-20260926.md` | 親CAT-Q型pilot。先頭に後日のfollowup参照があるが、本文の主表は親実験 |
| F2 | `OPEN_TERNARY_GUIDE.ja(4).md` | 9月27日の追加4候補まで。§6.6が追加検証 |
| F3 | `FINAL_REPORT.ja(2).md` | 200 GiB拡張後のresponse repair。今回の実行状況の最優先資料 |

F2の「最新campaign」とF3の「最新repair」は別の段階。F2で既に実測された5/64を、F3のR1-Uの成績に読み替えてはいけない。F3のrepair品質は**未測定**。

添付のローカル実験報告を証拠として読み、外部研究は別節で扱う。リンクされているJSONや未追跡trainer本体は、今回の添付に含まれていない。ローカル環境にだけあるこれらを、公開GitHubのHEADから再現したとは主張しない。

### 実測された品質の一覧

| 実験・候補 | EN PPL | JA PPL | 指示 | collapse | 結論 |
|---|---:|---:|---:|---:|---|
| 新devの固定BF16 | 949.591745 | 1769.886862 | 26/64 | 0 | 比較対照 |
| 親・full KL 1024更新 | 854.839305 | 1296.309906 | 3/64 | 1 | FAIL |
| 追加検証・通常文脈 | 914.929641 | 1123.057783 | 5/64 | 1 | FAIL |
| 追加検証・教師生成文脈 | 1338.845130 | 2043.305858 | 5/64 | 0 | FAIL |
| 追加検証・順序seed43 | 906.083581 | 1339.045038 | 3/64 | 0 | FAIL |
| 追加検証・順序seed44 | 1027.241225 | 1304.228194 | 3/64 | 1 | FAIL |
| 今回R0-F/R0-U/R1-F/R1-U | 未測定 | 未測定 | 未測定 | 未測定 | 各8更新で停止 |

出典：F1 §全モデル共同調整、F2 §6.6、F3冒頭表。順序seed43/44は同じwindow初期値からの並べ替えであり、全工程独立3seedの結果ではない。

## 2. 今回、更新すべき原因仮説

### 2.1 「教師completionが0」は現在の事実ではなくなった

F3では640件を生成済み。train512件で3426生成token、held128件で922生成token。全640件で実停止tokenを観測し、token IDを直接保存した。教師の回答が人手正解と一致する割合は未採点。[F3 §実行結果]

一方、実際にR1の8更新でloss対象になった回答位置は各枝42。**データを作った量と、学習で使った量は分ける。** 640件生成したから640件ぶん学んだ、という意味ではない。

### 2.2 「EOSを学んでいない」は監査に反する

`ACTUAL_MASK_AUDIT_V3.json`に基づく報告では、既存QA800系列で回答に加え、実停止token106・末尾template token107がloss対象だった。全2028系列で有効loss位置は226307。[F3 §実行結果]

従って、次を主要診断から外す。

- 既存QAが一切なかったという説明。
- 終了tokenを加えるだけで全問題が直るという説明。
- 旧版のmask監査の誤判定に基づいた修正。

ただし、停止を学ぶ機会の存在と、十分な学習・正しい自由生成は別。106/107の文字列表現や特殊な役割は固定snapshotで確認し、実生成の停止と末尾templateを混同しない。

### 2.3 A/B解凍は「動く」まで進んだが、効果は未測定

Uの両条件では410個のA/B tensorへ有限の非ゼロ勾配が流れた。R0-Uの連続10更新対5+5更新は一致した。[F3 §実行結果]

これは以下を意味しない。

1. すべてのhard符号が望ましく変わった。
2. 正しい回答が増えた。
3. R1-Uの長い実行や全データでの再現性まで完了した。

有限の勾配が存在しても、小さい更新が丸め境界を越えずhard codeが変わらない場合がある。CPUの反例を添付した。今後は勾配だけでなく、実更新量、符号変化率、teacher回答のfirst-token一致、held生成まで追う。

### 2.4 旧Cayleyの障害へ戻る必要はない

回転なしrecipeの既存runtime検査は再利用する。旧Cayleyのupdate1216停止は保全し、新repairの資源停止と混同しない。no-quant生成16例の一致は有用だが、量子化済みstudentの全cache経路まで確認したことにはならない。[F2 §6.4–6.6、F3 §実行結果]

## 3. 前の計画の問題：回答露出と予算が両立していない

前計画は65536入力token/枝と、8192回答loss位置という目安を併記した。しかし現データの集計では、65536入力tokenは1340回答位置・203完結回答に相当する。[F3 §実行結果]

計算すると、実際の回答位置率は約2.0447%、要求した率は12.5%。同じ密度で8192位置に達するには約400650入力token、約6.11倍の入力処理が必要になる。

これは**前計画の整合性不足**で、ユーザーや実行agentの能力を示すものではない。さらに8192は、このGemmaで効果が現れると証明された最小学習量ではない。8192未満という理由だけで、生成やheldの診断まで全停止する根拠にはならない。

### 修正方針

- 8192を「科学的な成功条件」から外す。旧条件変更を新計画へ明記する。
- 学習単位を、固定された512のtrain親/回答の1周とする。入力token上限は実際のscheduleから別に算出する。
- 回答内容位置、実停止位置、template位置、入力位置、反復を含む提示量、unique親数を別々に記録する。
- 短い回答を長くさせてtoken数を稼がない。終了済み回答に偽の続きやEOSを付けない。
- 回答lossは回答位置で正規化する。promptを長くしただけでloss比率が希釈されないことをテストする。
- 「1周で十分」とは仮定しない。まず1周の学習曲線とheldを測り、その後の追加学習を判断する。

512教師回答の平均生成長は3426/512≒6.69 token。停止を含めた実maskの位置数は別に数える。この集計だけを理由に、8192へ届かせるため同一回答を機械的に反復するより、複数例・複数文脈での汎化を観察する方を優先する。

## 4. 容量ではなく時間枠で止まっている

F3の時点では、既存時間66646.998秒、今回約1276.5秒、80%停止線69120秒。残りは約1196.5秒。一方、最短のR1-Fの残り195更新だけでも約3024.45秒。load、保存、held評価を含める前から入らない。

3 runのartifactは108845656903 bytes≒101.37 GiB。160 GiB停止線まで約58.63 GiB（約62.95十進GB）ある。200 GiBへ拡張したディスクは、この停止の主因ではない。[F3 §資源停止]

### 改訂予算案（未承認）

新phaseとして**上限10時間、80%停止線8時間**を明示承認してもらう案。履歴累計を消さず、旧phaseと新phase、全研究累計を並べて管理する。単にrun名を変えて旧時間制限を回避しない。

最初はR1-F/R1-Uの2枝に絞る。4枝の2×2因果比較を完了したとは呼ばず、**回答学習を共通にしたA/B解凍の比較**へ問いを限定する。R0の8更新smokeは履歴として保全する。

1更新が1回答+対応replayに相当すると仮定した計画計算：

| 項目 | 概算 |
|---|---:|
| F：512更新×15.51秒 | 約2.21時間 |
| U：512更新×17.60秒 | 約2.50時間 |
| 最適化だけの合計 | 約4.71時間 |
| 学習20%余裕+1時間の評価等reserve | 約6.65時間 |
| 提案する80%停止線 | 8時間 |

これはsmoke平均からの計画値で、実行時間保証ではない。実scheduleの更新数、長い系列、p90更新時間、model load、教師forward、export、held評価を確認して再見積もりする。更新数と例数が1対1でなければ表を使わない。

**入力token条件も改訂承認が必要**：65536/枝固定を、実scheduleによる1周（提案ハード上限262144/枝、2枝524288）へ変更する。既存pilot/campaignのより大きい累積上限も守る。追加時間だけで旧screen token条件を無断上書きしない。

実行許可のない本調査中に、GPU学習、上限変更、automation再開は行っていない。具体的な実行はCodex側で明示承認後に行う。

## 5. 外部研究との照合：根拠と適用限界

### 5.1 CAT-Q / LR-QAT

CAT-Qは中心・倍率・閾値とsoft→hardの学習を用い、最終表現では中心を加算しない。LR-QATは量子化の内側に低ランク補正を置く設計を示す。どちらも、現Gemma固定ゲート合格を示す論文ではない。今回は既存の独自適応を捨てず、未評価のA/B解凍を調べる根拠として位置付ける。[P1, P2]

### 5.2 ScaleQ-1.58：データの多様性と反復は別

ScaleQの同更新数比較では、校正文脈を増やす効果が反復増加だけと異なることを報告している。主対象はQwen系などの推論課題で、短い英日回答のGemmaへ必要token数を移植できない。示唆は、入力token・有効回答token・unique文脈・反復を分けて考えること。[P3]

### 5.3 LLM-QAT / SFTのloss範囲

元モデル生成を用いる量子化蒸留や、回答位置だけを学習する仕組みは公開研究・公式実装にある。ただし回答データを作るだけでは効果の実証にならず、実maskと更新を確認する必要がある。既存のQA/停止監査の訂正を尊重し、「EOSがない」という仮説を再利用しない。[P4, P5]

### 5.4 GKDと2026-09-22の低bit OPD研究

GKDはstudent自身の生成prefixへteacherの信号を与える。新しい `Train Where the Quantized Model Goes` も低bitモデルの同様の方向を報告する。ただし新論文は今回、arXiv検索の著者要旨まで確認でき、本文/手法の細部は取得できなかった。1.88等の実効bit数を、そのままG128対称三値の証拠にしない。[P6, P7]

適用するのは、teacher prefix上では改善するのにstudent自由生成だけ外れると判明した後。現在の短答回復を飛ばして新しい大規模RL/OPD実装を始めない。誤ったstudent tokenを正解としてCE学習することもしない。

### 5.5 Gemma三値の配布例：Terna-E2B

作者のモデルカードにはGemma-4-E2B-itを教師とした約1B tokenの初期配布がある。しかし英語中心で定量能力評価を保留し、データ・hyperparameter等は非公開と明記する。今回のQAT-unquantized revisionでも英日ゲートでもなく、重みの独立監査もしていない。従って「Gemmaの次回成功を保証する既知のrecipe」とは扱えない。[P8]

### 5.6 固定ソースの確認

GoogleのカードはQ4_0-unquantizedをQATパイプラインから取り出した研究用の高精度重みとして説明している。この固定ソース自体を別モデルへ差し替えて合格を作る提案はしない。[P9]

## 6.1 追加の実務改善：回答位置だけの全語彙logit計算

Hugging FaceのGemma4公開APIは`logits_to_keep`に系列位置を指定する経路を説明している。ローカルのtransformers 5.17.0と既存wrapperで対応を確認した上で使う候補となる。[P10]

意味は「語彙をtop-64へ削る」ことではない。**系列位置を減らしても各位置の全語彙は残す**。回答のtarget位置jは、同じ全文prefixのlogit位置j−1で予測する。先頭の回答tokenを落とさない。

たとえば語彙262144、3426位置なら全語彙logit保存はBF16で約1.67 GiB、FP32で約3.35 GiB。65536全位置のBF16保存は32 GiB。これは行列の生バイト数の計算で、peak VRAM・metadata・replay cacheを含まない。実際の位置数とdtypeは保存時に確認する。

教師は固定なので、同一prefix・同一モデル・同一実行設定の回答位置logitを一度cacheできる。studentのprefix hidden/KVは全205更新で変わるため、更新をまたいで古い値を使い回さない。prefixを切り捨てず、shared K/Vや勾配を維持する。

これは任意の効率化である。現在の時間枠に入るなら、複雑な新kernelを作るためにrepairを遅らせない。採用する場合はloss・勾配と生成の参照照合を行い、BF16丸めの差とsource/recipe変更を記録する。CPUの同等式検査は添付したが、ユーザーGPUの高速化は未測定。

## 7. 次の学習・診断

### 7.1 変更を最小限にした2枝

親1024の同じ学習stateを出発点にする。既存R1 smokeをresumeするのは、これまでのdata/order/optimizer/lossが新scheduleの厳密なprefixで、総step依存LRの変更もないことを確認できる場合だけ。それ以外は親から同じ規則で2枝を初期化し、旧smokeを保全する。

- **F**：μ/scale/thresholdのみ更新、A/B凍結。
- **U**：Fと同じdataとlossで、既存rank8 A/Bを解凍。

全205 hard forward、対象外重み固定、回転なしを維持する。新しいrank・回転・norm・LM head更新は同時投入しない。新しいA/Bをゼロで作り直さない。

### 7.2 既存R1 lossを保ち、tokenと例の単位を明示する

`L = 0.5 L_response + 0.5 L_replay`を比較の共通条件とし、既存実装の係数・温度・正規化を読む。responseは各回答の内容+実停止位置で平均し、その後例平均する。replayは一般文の所定のfull KL+CEを保つ。意味の変わるloss修正が必要なら新recipeとして両枝へ等しく適用する。[旧実行プロンプト]

回答1tokenと停止1tokenだけの例を、長文replayの全token数で割って弱めない。逆に停止tokenの繰り返しで数を増やさない。回答内容・初回答・停止のNLLとtop1を別に診断する。

### 7.3 heldへ必ず到達する

最初に既存128 heldのteacher、親studentを測り、凍結した部分集合も必要なら事前に決める。学習の1/4、1/2、1周などの限られた時点で、同じheld上のteacher一致、公式と同じEM、停止、NLLを記録する。これは選択用validationであり最終testではない。

8192未満だから測定しない、という制御を削除する。露出不足は結果の限界として記載する。予算と保存の安全条件は守り、正式devと未開封testを学習へ流用しない。

### 7.4 効果がなければ、観測に応じて分岐する

| 観測 | 次の小さい検証 |
|---|---|
| Uで勾配はあるがhard回答lossもcodeも動かない | surrogate、clip、閾値距離、実更新量、optimizer inclusionの診断 |
| 少数のtrain回答にも適合できない | 分離した16 train例のfit probe。rank/目的関数を一度に変えない |
| trainだけ改善しheldが改善しない | 文脈多様性、過学習、出典/課題/長さの偏りを確認 |
| teacher prefix上は改善するが自由生成が外れる | 限定的なstudent-prefix教師蒸留（GKD型）を別比較として検討 |
| 書式だけが違う | 生成とparserの診断。正式scorerの改変で救済しない |
| 一般文PPLだけ悪化する | replayとの勾配/配分を測る。正式閾値を上げない |

これらは条件付き案で、全て同時に実行しない。

## 8. 成功への確信を、観測可能な条件へ落とす

同じprefixと同じ生成処理で、teacherの一位logitと二位の差をm、teacher/student logit差を共通定数を除いて最大εとする。有限で同じ語彙support上なら、**m > 2ε はstudentの一位がteacherと同じになる十分条件**である。

理由：teacher一位yと任意の競合kについて、studentでの差は最悪でも `(zT_y-zT_k)-2ε` なので正になる。この条件が同じpromptから実停止までの全teacher prefixで成立し、cache・logit processor・停止規則も同じなら、帰納的に同じgreedy系列になる。

これは次を保証しない。

- その条件へGemmaを学習で到達させられること。
- teacherが人手正解に正しいこと。
- 有限のheldでの一致が未開封testへ一般化すること。
- PPLや全固定ゲートの自動通過。

平均KLが小さいことより、回答prefixごとのtoken一致やmarginを追う方が、生成崩壊の診断には直接的。m=0の同点や処理後のsupport差では、この単純な証明を適用しない。CPU検査で十分条件の実装と、小KLでもargmaxが逆転する反例を確認した。

## 9. 実行した検査と限界

添付`verification/audit_plan.py`は9検査を実行し、9/9成功した。

1. 旧時間枠では最短枝の最適化残量すら収まらない計算。
2. 65536入力tokenと8192回答位置の不整合。
3. 回答例平均がmaskされたprompt長へ依存しないこと。
4. padと同IDでも本物の停止位置を失わないmask。
5. loss位置だけのLM head計算のloss/勾配一致（合成FP64）。
6. centered margin十分条件の合成500例での検査。
7. 小KLとargmax不一致の両立。
8. 非ゼロA/B勾配とhard符号不変の両立。
9. 全語彙正規化を保つchunk KLのloss/勾配一致。

環境はPython 3.13.5 / torch 2.10.0+cpu、GPUなし。ユーザー環境のGemma4 forward・品質・Windows ROCm・中断再開を代行したものではない。個々のJSON/raw64回答/source archiveが未提供なので、実装バグの確定診断はしていない。

## 10. 参照した一次資料

以下は2026-09-27に確認。外部論文はGemmaの固定受入条件の証明ではなく、設計の裏付けまたは適用限界として使用した。

- **P1 CAT-Q**：https://arxiv.org/html/2606.26650v1 （本文確認）
- **P2 LR-QAT**：https://arxiv.org/html/2406.06385v3 （本文確認）
- **P3 ScaleQ-1.58**：https://arxiv.org/html/2608.01078v1 （本文、data/iteration比較確認）
- **P4 LLM-QAT**：https://aclanthology.org/2024.findings-acl.26/ （著者要旨確認）
- **P5 Hugging Face SFT Trainer**：https://huggingface.co/docs/trl/sft_trainer （completion/assistant lossの公式説明確認）
- **P6 GKD**：https://deepmind.google/research/publications/48050/ （公式著者要旨確認）
- **P7 Train Where the Quantized Model Goes**：https://arxiv.org/abs/2609.26708 （検索で返されたarXiv著者要旨のみ。直接の本文/HTML/PDF取得は失敗。再現recipe未確認）
- **P8 Terna-E2B**：https://huggingface.co/GoAutomateAI/terna-e2b-GGUF （作者カード確認。リンク先Zenodo本文取得は失敗。重み・GGUF中身未監査）
- **P9 Google固定モデルのカード**：https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized （カード確認。mutableなカードの説明と固定revision実験を区別）
- **P10 Hugging Face Gemma4 API**：https://huggingface.co/docs/transformers/model_doc/gemma4 （公開APIのlogits_to_keep確認。ローカル5.17.0での動作は要確認）

## 最終提案

次の主実験は、**新量子化方式の総入替ではなく、回答単位・実行予算・評価予約を整えたR1-F/Uの完走**。現段階で確信できるのは、旧予算が不整合だったことと、repairの品質がまだ測られていないこと。モデル品質の成功は、保存した全205候補を同条件BF16に対して実測して判断する。


---

# Codex 6 Sol向け：response repair v2 — 予算整合・回答単位の比較・hard評価まで完走

作成：2026-09-27 JST。前のresponse-repair計画の追記・改訂。新しい量子化アルゴリズムへの置換ではない。

## 0. 実行権限と今回の変更

この文書の目的は、全205 hard ternaryの固定品質ゲートを実際に通すための検証である。成功を保証したり、停止中の実験を完了・不合格へ読み替えたりしない。

**このMDを受け取っただけでは、GPU jobや資源上限の変更を許可されたとみなさない。** ユーザーの明示したローカル実行依頼と、次の資源改訂の承認を、会話から記録する。承認がなければread-only監査・schedule・必要額の提示まで行い、上限を無断で拡張しない。

### 改訂の提案値（承認前は無効）

```yaml
plan: gemma4-response-repair-v2
resource_amendment:
  explicit_user_approval_recorded: false
  new_phase_wall_clock_cap_seconds: 36000       # 10時間という提案
  new_phase_quality_not_passed_stop_seconds: 28800 # 80%、8時間
  screen_scope: paired_R1_F_and_R1_U
  primary_endpoint: one_pass_over_512_frozen_repair_train_examples
  max_student_nonpad_per_arm: 262144             # 旧65536/枝からの改訂案
  max_student_nonpad_two_arm_total: 524288
  minimum_answer_positions_for_permission_to_evaluate: null
  artifact_total_cap_GiB: 200                    # 既承認上限、増やさない
  artifact_stop_GiB: 160
  gpu_workers: 1
  final_test: SEALED
```

全研究の累積時間とtokenを消さない。新phaseとしての時間会計を明示承認された場合も旧ledgerを保全し、phase別・lifetime合計を並記する。既存pilot/campaignの累積token上限など、ここで変更していない制約はそのまま守る。複数のrunへ分けて規制をすり抜けない。

**8192回答位置という旧目安を、評価開始の必須条件として使用しない。** これは固定品質ゲートの緩和ではない。8192がGemmaで必要十分と証明されていないこと、旧入力予算と整合しなかったことを変更記録に残す。回答露出は測定して報告する。

Ollama併用を維持。旧Cayley marker、automation PAUSED、final_test SEALEDを維持。元モデル・旧runs・data・venv・未追跡物を消さない。Git add/commit/push、外部クラウド課金、driver/電圧変更をしない。

## 1. 既知の状態 — 不要な再調査を繰り返さない

1. 正準205の親1024 checkpointはhard export/reloadと新dev反復が一致。manifest:
   `fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`
2. 親新devはEN854.839305、JA1296.309906、3/64、collapse1でFAIL。対応BF16はEN949.591745、JA1769.886862、26/64、collapse0。
3. 今回repairはR0-F/U、R1-F/Uが各8更新。held・正式dev・new hard bundle未測定/未作成。8更新結果をFAIL_QUALITYとラベルしない。
4. 教師生成はtrain512/held128で既に保存。train3426/held922生成token、全640件で実停止。生成し直す前に既存cacheを調べる。
5. `ACTUAL_MASK_AUDIT_V3.json`が正。QA800系列は回答/実停止106/末尾template107を学習している。「EOSがない」という旧仮説を再導入しない。
6. Uの410 A/B tensorへ勾配が流れ、R0-U 10対5+5は一致。これをR1-Uの未検査経路の検査代用にはしない。
7. 外積の固定順序和、non-reentrant checkpointing、8更新保存、逐投影exportの安定した実装を維持。
8. 従来の教師生成文脈followupでは通常/生成とも5/64。今回のpaired repairの結果と混同しない。

固定ソース:
`google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`

35層の正準205 Linear、row-wise G128、回転なし、最終`FP32 scale × {-1,0,+1}`。対象外重み固定。205は全パラメータを意味しない。推論時にA/B、μ、threshold、連続残差、追加normを使わない。

## 2. read-only preflightと必要JSON

`AGENTS.md`、`docs/AGENTS.md`、最新説明書、親/追加検証/repairのFINAL_REPORT、旧response-repair指示書を読む。実在パスを確認し、旧pathを想像して作らない。

今回repairの次のファイルを優先する。

```text
RUN_MANIFEST_V2.json
RESOURCE_AMENDMENT_200G.json
RESOURCE_LEDGER_V2.json
ARM_COMPARISON.json
REPAIR_SPLIT.json
SCREEN_SCHEDULE.json
ACTUAL_MASK_AUDIT_V3.json
GENERATION_PATH_PROBE.json
RUNTIME_REPLAY_REPORT.json
ARTIFACT_REPORT.json
FINAL_TEST_STATUS.json
source_archive/SHA256_V2.json
```

model/source/interface、現在のprocess、runs junction、torch/transformers/ROCm、空きdisk/RAM/VRAM、現存checkpointのhashを保存。未追跡trainerはsource archiveとhashで読む。HEADだけを調べて再現したと言わない。

Ruffの小修正が必要ならsourceを新versionへcopyしdiff/hashを保存。古いcheckpointが指すscriptを上書きしない。lint整理を品質実験の代わりにしない。

## 3. 予算とscheduleを、学習開始前に閉じる

### 3.1 実データから算出

既存512 repair-trainの各例について、以下を数える。

```text
parent_id, language, task_type, example_id
prompt_length, response_content_positions, actual_stop_positions
trailing_template_positions, input_nonpad_positions, response_loss_positions
replay_example_id, replay_loss_positions
teacher_truncated, teacher_empty, teacher_stop_observed
```

heldは学習に使わない。512親が本当に独立か、同一parentの派生例がsplitをまたいでいないかを既存監査へ照合する。必要なら件数を修正し、その変更を学習前に記録する。封印test本文を開かない。

1更新が「1回答+1replay」か、2forwardの逐次更新か、勾配蓄積かを実装から特定。`update`・`example`・`token`の単位を混同しない。

F/Uに同じ回答順、replay順、mask、更新/蓄積規則を固定する。1周は各repair例を一度使うことで定義する。generated IDとloss位置は別に数える。長文回答へ変更してtokenを水増ししない。

### 3.2 終点を先に確保

最適化だけでなく、開始時held、終点held、hard export、fresh-process評価、checkpointの時間/disk reserveを予約する。標準案はpairの全最適化見積りに20%の余裕と少なくとも1時間の測定等reserveを加えるが、既存実測が大きければそちらを使う。

旧smoke平均では512更新/枝を仮定したpair最適化は約16952秒、20%余裕+3600秒で約23943秒。これは保証ではない。実scheduleとp90/長系列の更新時間から再見積もりし、承認済みstop線以内か確認する。

新しい技術改善をしないと予算内に入らない場合、先に小さな診断・測定のみの計画を提出する。学習だけ開始して評価用予算を使い切らない。予算が不足する場合は「現方法の失敗」ではなく`BUDGET_BLOCKED`とする。

GPU故障/NaN/容量不足等の停止条件は維持。回答tokenが旧目安未満であるだけなら、予定したheld計測を中止しない。

## 4. データ監査と生成診断 — 範囲を限定して観測する

### 4.1 640教師回答を再利用

既存token列とstopを保持。人手答えが既存train/heldデータにある場合、teacherのhuman-EM、teacher/studentのteacher-EMを別々に記録する。teacherが正しいと仮定しない。

空回答、即停止、wrong language、切断、重複、異常反復を集計。生成後に都合の良い回答だけ選んでheldを変えない。生成前の除外規則を尊重する。source/license/parent IDの追跡は維持。

### 4.2 既存新dev64回答はread-onlyで分類

raw generated IDs、raw text、official parsed text、stop reason、expectedとteacher/candidateの一致を軽量JSONへまとめる。内容誤り・余計な語・言語違い・prompt継続・繰り返し・parser差を、根拠付きで分類。分からなければunknown。

それらの問題/期待回答/言い換えをtrainへ流用しない。scorer修正、後処理、lookupでEMを上げない。診断カテゴリは品質ゲートを置換しない。

### 4.3 生成経路はquantized studentでも点検

既存のno-quant16例は再利用。新しいtrain/held由来少数例の同一prefixで、親hard studentのfull forwardとcache decodeを比較する。no-quantの合格をquantized経路の証明と混同しない。

小さい数値差を即バグとはしない。top1、teacher一位のmargin、最初のtoken分岐、position/mask/shared K/V/cache resetを確認。明白な不整合だけを新recipeとして両対照へ修正する。旧Cayleyの長い再現性調査へ戻らない。

## 5. R1-F / R1-U paired pilot

### 5.1 出発点

既存8更新checkpointが、新scheduleの同一prefix（data/mask/loss/LR/optimizer/RNG）と厳密に対応しているならresume可。その場合、既済8更新を1周の一部として数える。

総step依存LRや順序が変わる場合、親1024 checkpointから両枝を同じ規則で新規開始する。旧smokeは保全。同一data履歴でない2checkpointを直接比較しない。学習stateを推論用trit bundleから逆算したと仮定しない。

更新前に既存の再export一致証拠を再利用し、必要な差分だけ検証。形式を変えなければ全205再exportを毎回繰り返さない。

### 5.2 2枝の唯一の主差

| arm | data/loss | 学習変数 |
|---|---|---|
| F | 教師回答loss+一般文replay、同じ順序/係数 | μ/scale/threshold、A/B凍結 |
| U | Fと同じ | μ/scale/threshold+既存rank8 A/B |

これは旧2×2全体ではなく、同じresponse intervention上のA/B解凍比較。R0の未完走結果を完全対照として引用しない。

全205 hard forward、対象外固定、保存時三値だけを維持。A/Bを新たに両方ゼロ初期化しない。既存factor LR、A/B LR、AdamW beta/eps/decay/clipを実設定から保存し、片方だけ変更しない。

### 5.3 lossは既存R1を忠実に確認

初期案は既存R1の以下。現実装と違う場合、旧recipeの意味を勝手に読み替えず差分を記録する。

```text
T = 2
L_response = example_mean(token_mean_over_generated_content_and_real_stop(
    CE_at_T1 + 0.5 * T^2 * full_KL_at_T))
L_replay = example_mean(token_mean_over_valid_replay_targets(
    T^2 * full_KL_at_T + 0.1 * CE_at_T1))
L_total = 0.5 * L_response + 0.5 * L_replay
```

promptにresponse lossをかけないが、prefixを計算/勾配の文脈から外さない。回答のtarget jはlogit j−1。padと実停止が同IDでも位置maskで区別。末尾templateを実生成の停止として水増ししない。全語彙正規化を維持し、top64へ戻さない。

### 5.4 新規経路の検査は最小限で十分に

既存F/runtimeを参照。U全410 tensorのoptimizer inclusion/grad/updateを確認する。R1-Uの新recipeで未検査なら、連続10対5+5を一度実行する。合格済みの同一recipeを大量に反復して予算を消費しない。

勾配が有限であることと、hard code・回答が改善することは別。loss、回答/停止各NLL、first-token top1、code flip、effective scale変化、surrogate飽和を低コストな頻度で記録する。code flipを大きくすること自体を目的にしない。

## 6. 評価の終点と選択

最初にheld128で固定BF16と親studentの基準を記録する。必要なら事前固定した32例を中間観測用に使い、1/4、1/2、1周の限定回数で同じ例を測定する。中間観測はvalidationであり未開封testと呼ばない。

必須指標:

```text
teacher-human EM (available labels only), student-human EM
student-teacher exact output agreement
first answer token agreement / teacher-token rank / logit margin
answer-only CE and full KL; stop-only metrics separately
free-running output IDs/text/length/actual-stop/cap/collapse
replay EN/JA NLL against matched BF16 and parent
actual_input_tokens / response_positions / unique_parent_count / repeated_exposure
```

F/Uは同じpaired casesで比較する。1問差を大発見にしない。必要ならdiscordant件数やpaired bootstrapを補助として記録するが、正式品質ゲートは置換しない。

**8192未満でも終点heldを必ず測る**（ハード資源安全停止が優先）。1周のデータが不足している可能性は報告の限界として残す。無理に回答を伸ばす、heldを変更する、正式devで繰り返し候補を選ぶことはしない。

heldでどの枝を正式devへ進めるかの規則を事前固定する。例：collapse、human-EM（なければteacher一致）、replay悪化、同点時の親からの変化量を記録した上で1候補だけ凍結。基準自体を評価後に作らない。改善がない場合も、予算内で保存した代表候補と不合格/未確定の理由を報告する。

## 7. 任意の効率化 — pilot完走を遅らせない

teacherは固定なので、同じprefixのloss位置だけのfull-vocabulary logitsをcacheする案は可。transformersのローカルGemma実装で、`logits_to_keep`などによる系列位置選択が正しく使えるか確認する。

- 選ぶのは系列位置で、語彙は全て残す。
- 学習prefixは削除せず、target jをlogit j−1で予測。
- studentの更新をまたいだhidden/KVの使い回しは禁止。
- teacher cacheはmodel/input/mask/position/実行設定/dtypeをhashに含める。
- raw logitがBF16ならその保存は可。元がFP32なら無断でBF16へ丸めない。
- 小さい固定例で旧経路とのloss/gradient/token照合を行う。新行列形状での丸め差も記録。
- ピークVRAMが減る・高速になると測定前に断定しない。triton/新attentionkernel/新driverを今回の必須依存にしない。

cacheなしでも予算へ入るなら、この最適化を完成条件にして足止めしない。

## 8. 失敗時の分岐 — 次に測ることを具体的に

1. **trainの短答すら学習しない**：既存trainから固定16例でfit probe。hard code/scaleが変わるか、surrogate、mask、grad、optimizerを検査。小例への適合は汎化の証明ではない。形式変更へ逃げない。
2. **trainだけ改善**：unique文脈を増やす可能性を検討。同じ回答の反復tokenだけで十分なデータがあると言わない。
3. **teacher prefixのtop1は回復、自由生成だけ崩れる**：GKD型student-prefixを別事前登録で少量検討。studentの誤出力を正解としてCEしない。今phaseに追加実装/長期学習を勝手に詰め込まない。
4. **回答は合うがformatが違う**：データとgeneration/parserを診断。新devの答えを丸暗記させたり、scorerを緩めたりしない。
5. **F/Uともheld改善せず**：rank8の限界と結論する前に十分な更新の有無と正しい勾配を確認。rankを増やす時は別実験。推論時のfloat adapter追加で三値成功と称さない。

## 9. hard保存と固定ゲート

選んだ学習stateから205件のcodes/scalesをexport。親manifestの再export一致と、新しい候補の品質を別々に記録。学習用A/B/μ/threshold/masterや元対象BF16残差を読まないfresh processで再構成する。対象外hashを照合。

候補の独立export2回・fresh評価2回は、以前の親ではなく**新候補**について実行する。巨大な重複ファイルは新runの仮領域に限定し、比較後の取り扱いも記録する。旧artifactは削除しない。

固定new-devの既存BF16を使う場合の境界:

```text
EN PPL <= 968.5835799
JA PPL <= 1805.28459924
instruction_correct >= 25 / 64
collapse_count = 0
composite > 0
all 205 names/shapes/G128/source/interface/protocol matched
```

BF16条件が正当なバグ修正などで変わったなら別プロトコルとして両者を再測定し、古い境界を混ぜない。exact文字列比較、64token上限、greedy、thinking=false、eager、PPL128/64を無断変更しない。

25/64は全ゲート合格を意味せず、collapse/PPL/compositeも必要。28対象部分候補や旧v4/v5を全205の最終受入に代用しない。最終testは明示許可・dev合格・recipe凍結等の既存条件が整うまで開けない。

## 10. 完了報告の形式

報告の最初に、以下を分けて示す。

```text
IMPLEMENTATION: PASS / PARTIAL / FAIL
RUNTIME: PASS / PARTIAL / FAIL
EXPERIMENT_ENDPOINT: COMPLETE / BUDGET_BLOCKED / RUNTIME_BLOCKED
EXPOSURE: counts and limitations, not an invented scientific PASS
ARTIFACT: NEW_CANDIDATE_EXPORTED / PARENT_ONLY / NOT_EXPORTED
QUALITY: PASS / FAIL / NOT_MEASURED
FINAL_TEST: SEALED (access_count)
```

提出物（ファイル名は新規提案）：

- `FINAL_REPORT.ja.md`：実更新数、実入力・回答位置、時間、各品質値、限界。
- `PLAN_AMENDMENT.json`：時間/token/露出条件の改訂と明示承認の根拠。未承認はfalse。
- `PREFLIGHT_FEASIBILITY.json`：schedule全量、評価reserve、p90/平均、上限との整合。
- `DATA_EXPOSURE.json`：train/held、実mask、unique/反復、content/stop/template。
- `PAIRED_ARM_RESULTS.json`：F/Uの同じcase比較、held基準と学習曲線。
- `GENERATION_DIAGNOSIS.json`：既存64回答のread-only分類と少数prefix診断。
- `LEARNING_DYNAMICS.json`：factor/A/B grad、update、codes/scaleと回答token診断。
- `ARTIFACT_AND_QUALITY.json`：新保存物、hash、fixed-dev fresh2回、同条件照合。
- `RESOURCE_LEDGER.json`：phase/lifetime、student/teacher/eval/IO、disk/VRAMの範囲。
- `FINAL_TEST_STATUS.json` と `source_archive/SHA256.json`。

本文だけでなく、機密/個人情報を除いた上記の軽量JSONもユーザーへ渡す。参照だけを大量に並べて、次の分析者が中身を読めない状態にしない。raw64回答のうち機密情報が含まれるものは伏せ、hash/診断だけ残す。

次の学習を無期限継続せず、完走した1周の結果と保存物をまず提出する。事前に許可された余剰予算があっても、根拠なく枝を増やさない。「必ず成功」といった文章ではなく、全205のhard保存物が固定ゲートを通ったことを成功の証拠とする。
