# Codex 6 Sol向け：全205 hard ternaryの指示応答回復

**計画名：`gemma4-t3-response-repair`／2026-09-26**

> この文書は、ユーザーがこの計画のローカル実行を明示的に依頼した場合の作業指示である。説明書・研究報告として受け取っただけではGPU jobを開始しない。毎時automation、旧Cayley停止marker、新final_testの封印はこの計画でも解除しない。
>
> 目的は実際の固定品質ゲートを通すこと。成功を保証したり、基準を変えてPASSを作ったりしない。完了した実装・実験と品質合格を別に報告する。

## 1. 目標と現在の出発点

ゼロから三値化方式を作り直さない。既存 `gemma4-catq-no-rotation-20260926-001` の1,024更新checkpointを出発点に、**回転なし・正準205投影・row-wise G128・対称scale×{-1,0,+1}**を保ち、英日PPLを保持しながら指示応答と停止を回復させる。

既存新devのBF16はEN 949.591745／JA 1769.886862／指示26/64／collapse0。1,024更新候補はEN 854.839305／JA 1296.309906／指示3/64／collapse1。composite +0.020762449でもFAILである。

既存hard bundle manifest SHA-256：

`fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`

今回の合格条件は、同条件比較で以下の全て。

```text
canonical_targets = 205 (names/shapes fixed)
group_size = 128, row-wise
runtime weight representation = FP32 scale × hard trits, reconstructed to BF16
english_ppl <= 968.5835799
japanese_ppl <= 1805.28459924
instruction_correct >= 25 out of 64
collapse_count = 0
composite > 0
source / interface / data / execution protocol matched
```

25/64は固定された2ポイント低下以内の条件から算出した値であり、新しい緩和ではない。exact matchの正規化や回答抽出を都合よく変えない。

## 2. 重要な既知事項

- 前campaignは全205のno-quant BF16一致、独立一更新、checkpointingあり/なし、連続10対別プロセス5＋5、hard export、fresh品質2回を通した。
- 1,024更新の共同調整は中心・scale・閾値だけがtrainableで、A/Bは凍結だった。
- 教師自己生成completionは0token。teacher logit利用とteacher回答列利用は別。
- 164,325 non-pad tokenはすべてhard-only。ただし2,028校正系列のうち1,024系列までで、収束確認ではない。
- GPU低ランク積に由来する勾配不一致へ、新recipeでは固定順序の外積和を採用したと報告されている。通常matmulへ勝手に戻さない。
- 旧Cayley campaignは更新1216の`BLOCKED_RUNTIME_EQUIVALENCE`で保全。新recipeの成功を旧障害の修復と書かない。
- 固定ソースは `google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`。
- HEADは `8f47d526a62015089a42f219aaf3cd077037ddfa` だが未追跡コード・data・runを含む。HEADのみで再現したと主張しない。

## 3. 先に読む・記録する

`AGENTS.md`、`docs/AGENTS.md`、最新 `OPEN_TERNARY_GUIDE.ja.md`、既存campaign `FINAL_REPORT.ja.md` と次のJSONを、実在パスを確認して読む。

```text
RUN_MANIFEST.json
RUNTIME_CONTRACT_REPORT.json
CHECKPOINTED_RUNTIME_REPORT.json
ARTIFACT_REPORT.json
FRESH_RELOAD_REPORT.json
RESOURCE_LEDGER.json
FINAL_TEST_STATUS.json
TAIL_MASS_AUDIT.json
FULL_KL_PROBE.json
RECOVERY_EVENT.json
CODE_AMENDMENT_INSTRUMENTATION.json
```

現在のbranch、dirty diff、未追跡ソースのfile hash、Python/torch/transformers/ROCm、GPU、実行中プロセス、runs junction先、空きdisk、利用可能な学習checkpointを記録する。read-only確認から始める。

`D:\VibeCoding\OpenTernary`、`.venv-rocm\Scripts\python.exe`、`E:\OpenTernary\runs` は過去の記録であり、現在も一致するか確認する。source、旧runs、data、venv、未追跡物を削除・上書き・Git addしない。commit/push、cloud課金、公開、ドライバ更新、電圧設定変更、automation再開をしない。

新run名を一つ作り、計画・変更点・hashを事前登録する。複数のGPU workerを同時起動しない。ユーザーが併用を希望したOllamaを勝手に止めない。

## 4. Phase A — 出発点を固定し、生成とデータの問題を切り分ける

### A1. 学習checkpointとhard bundleの一致

1. 1,024更新の学習変数A/B、μ、scale、threshold、固定W0等を復元する。
2. 更新前に既存と同じhard exporterで再構成し、各投影のcodes/scalesとmanifestを既存bundleへ照合する。
3. 学習用変数を読まないfresh processで、既存PPL・生成の再現を確認する。既存fresh reportと同じテストを重複して大量実行せず、必要な範囲に限定する。
4. hard bundleしか存在せず学習stateを復元できない場合、A/Bやμを逆算できたと仮定しない。`BLOCKED_TRAIN_STATE_MISSING`として不足ファイルを列挙する。別初期化は明示した別実験にする。

以降の4枝は同じ重み・latentから始める。optimizerは新しいrepair-stageとして全枝で同じ初期化規則（主案：step0、moments0）を使う。元runのoptimizerを混ぜたり、片方だけ引き継いだりしない。既存runはそのまま残す。

### A2. 現在の64回答をread-onlyに分類

既存 `pilot1024_new_dev_fresh_*.json` 等の実在ファイルから、64件のteacher/candidate出力を照合する。次を `GENERATION_DIAGNOSIS.json` に保存する。

```text
case_id, language, teacher_correct, student_correct
teacher/student generated_token_ids
raw decoded text, official parsed text
stop_reason: actual_stop_token / max_token_cap / empty / other
actual_stop_token_id, generated_length
official_collapse_flags
diagnostic categories (may overlap):
  factual_or_extraction_error / extra_text_or_format / wrong_language /
  prompt_continuation / nontermination / repetitive / parser_disagreement / unknown
```

診断分類・token F1等を合否へ代用しない。根拠がない分類はunknownにする。期待回答、失敗問題、言い換えをtrainへコピーしない。現在の64問を暗記させるoptimizerやlookupを作らない。

### A3. 新しい分離済みtrain/heldだけで生成経路を点検

16〜32例の小さい診断集合で、教師とstudentを次の条件で比較する。

- 同一prefixのfull-sequence forwardとprefill＋逐次cache decode。native Gemma実装を使い、position、attention mask、shared K/V、cache resetを記録する。
- wrapperをno-quantにした生成と固定BF16の生成。既存no-quant forward合格を生成全体の合格と同一視しない。
- 教師が生成した正しいtoken prefixを与えた場合の回答NLL/first-token top1/marginと、student自身のfree-running生成を比較する。
- checkpointing、train/eval、dropout、teacher stop-gradient、dtype、logit処理が想定通りか確認する。

forwardとdecodeに小さい浮動小数点差があるだけで直ちにバグと断定しない。同じ比較をBF16対照でも行い、token分岐と大きい差を調べる。明白なcache/template/labelバグが見つかった場合は、recipeバージョンを分け、BF16とstudentを両方再測定する。candidateだけ有利に変更しない。

### A4. データ・loss mask監査

既存2,028系列について、raw text、chat template、prompt prefix、completionの有無、label shift、mask、EOS/EOT、cutoffを集計する。

```text
nonpad_input_tokens
loss_active_tokens
prompt_tokens
assistant_content_tokens
assistant_stop_tokens
teacher_generated_completion_tokens
human_answer_tokens
counts_by_language_and_task
truncated_response_count / zero_answer_loss_count
```

「teacher生成0だから指示train0」と推論しない。終了tokenのIDは固定snapshotから読む。padと終了が同じIDでも、本物の終了位置のlossを消さない。全体token IDの一致だけでなく、**どの位置にlossが乗るか**を監査する。

### A5. 保存・実行の既存安定性を再利用する

F枝は既存recipeの検査を参照し、不必要に旧Cayley調査をやり直さない。U枝は全205 A/Bに勾配が流れるため、新しい独立一更新、checkpointing有無、連続10対5＋5を短く検査する。固定順序外積和とnon-reentrant checkpointingを維持する。

新しいbackwardが不一致なら、U枝だけ`BLOCKED_UNLOCKED_RUNTIME`とし、F枝のdata interventionまで自動的に停止しない。F/Uを同条件で比較できなかった限界を記録する。浮動小数点の基準を結果を見て変更しない。

## 5. Phase B — 教師回答データを作る

### B1. contaminationとsplit

既存train出典のparent document単位で、repair-trainとrepair-selection-heldを分ける。最初の目安はtrain512例、held128例、英日各半分。十分な独立例がない場合は不足を記録し、テスト問題を流用しない。

新dev、旧v1〜v5、final_testの既存除外manifestに対して、ID・親文書・normalized text・近似重複を監査する。final_test本文を開いて照合しない。既存管理された除外hash/ID等を使い、アクセス0の契約を保つ。近似重複監査は言い換えを完全排除する証明ではないと記載する。

promptは、既存の正当なtrain QA、抽出、分類、短い書式制約から作る。実運用の範囲に基づく汎用的な設定にし、64失敗問に合わせた専用問題を作らない。出典・revision・licenseを既存data pipelineで追跡する。

### B2. teacher生成

固定BF16ソース・eager・thinking=false・greedy・num_beams1・実在chat templateを使う。最初は生成上限64で、teacher出力tokenを直接保持する。

```text
prompt_input_ids + actual_teacher_generated_ids
```

decode→再tokenizeした列が必ず同じとは仮定しない。プロセッサが作るgeneration prefixと一致していることをテストする。終了tokenを実際に生成した回答を完結例と数える。上限で切れた回答へ終了を捏造して付けない。cutoffが多い場合は、理由と事前変更を記録した別データ設定で上限を増やすか、censored例として明示する。正式評価64tokenは変えない。

空・異常反復等の除外規則は生成前に固定し、除外件数を全て記録する。teacherの正答率が分かるtrainでは別記するが、「teacherが出したので正しい」とは扱わない。devの成功失敗を使って例を選ばない。

`max_train_length`は現在のtrainerとメモリ実測から事前に固定する。初期候補はprompt＋回答の合計512token以下だが、これは提案値であり動作保証ではない。長い文書はteacher生成前に同一規則で文脈を整え、そのpromptで生成・学習する。生成後に回答末尾だけを黙って切らない。sequence長を増やす時も少数例のforward/backwardでpeakを再計測する。

### B3. loss mask

各系列についてprefix位置はresponse lossから除外し、生成回答と実終了tokenは含める。最後のprompt logitが最初の回答tokenを予測する1token shiftを検査する。paddingは位置maskで除外する。

native codeの明示maskを主案とし、TRLや新しいattention kernelを導入することを目的にしない。`assistant_only_loss=True`という文字列だけで正しくmaskされると思わない。固定tokenizerのtemplateがmaskを返せるか、もしくは直接連結したtoken境界で正しく作ったかを検査する。

## 6. Phase C — 2×2 factorial screen

### C1. 4枝

| arm | objective/context intervention | trainable parameters |
|---|---|---|
| R0-F | 既存校正・既存full KL＋CEの継続対照 | μ、scale、threshold。A/B frozen |
| R0-U | R0-Fと同じdata/order/loss | μ、scale、threshold＋既存rank8 A/B |
| R1-F | teacher回答mask loss＋一般文replay | μ、scale、threshold。A/B frozen |
| R1-U | R1-Fと同じdata/order/loss | μ、scale、threshold＋既存rank8 A/B |

R1は「データ＋loss配分」の介入であり、dataだけのablationではない。F/Uは同じrank、同じ初期latent、同じdataを使い、A/Bの自由度の効果を比較する。

全枝で205投影のhard forwardを維持する。高精度残差を混ぜて一時的に良いlossを出し、hard結果として報告しない。対象外重みは固定し、追加normやLM head調整へ逃げない。rank64は今回の主screenへ同時投入しない。

### C2. optimizerと勾配

μ/scale/thresholdは既存のAdamW設定を参照し、主案のLR1e-4を保持する。実weight_decay、betas、eps、clipを読み取り、未記載値を推測しない。UのA/B LRは新提案値3e-5とし、全枝の規則を登録する。解凍するだけで新しいA/Bをゼロ初期化し直さない。

固定順序外積和で `V=W0+cBA` を作り、その内側で三値化する。初回更新前のF/U forwardとhard codes/scalesは一致しなければならない。Uでは全205の予定されたA/Bがoptimizerに含まれるか、requires_grad、有限gradient、更新normを記録する。

持続して全てゼロの勾配、死んだsurrogate、正のscale/threshold制約違反を調べる。単一stepで全parameterのgradientが必ず非ゼロになることは要求しない。code変更率、zero率、固定V順序の反転率を診断するが、数値を大きくすることを目標にしない。

### C3. response loss（R1）

R0の実装は実際の既存定義を保持し、T^2係数の有無も記録する。R1は以下を初期案として実装する。

```text
Td = 2
L_response = mean_over_examples(
    mean_over_actual_answer_and_stop_positions(
        CE_T1(teacher_generated_token, student)
        + 0.5 * Td^2 * KL_full(teacher_Td || student_Td)
    )
)
L_replay = mean_over_examples(
    mean_over_valid_next_token_positions(
        Td^2 * KL_full(teacher_Td || student_Td) + 0.1 * CE
    )
)
L = 0.5 * L_response + 0.5 * L_replay
```

回答dataと一般文のtokenを一緒の分母にして、長いpromptがresponse lossを薄めないようにする。gradient accumulationで実装する場合も、例・領域・maskごとの分母が上記と等価かテストする。パディングや無回答のゼロ分母を黙って処理しない。

teacherは固定BF16でstop-gradient。full KLの分母は全語彙logsumexp。8192語chunkごとの独立softmaxへ変えてはいけない。top64へのfallbackでmemoryを逃がすなら別のrecipeとして中止・報告し、full KLと偽らない。

### C4. 予算

主screenは各枝 **2^16=65,536 student non-pad入力token** を初期予算とする。4枝合計2^18。完結系列単位で上限をわずかに超える場合はその分を記録し、黙ってtokenを切って回答を消さない。

R1の回答loss有効token、実終了token、ユニーク完全回答数を別計上する。小予算で十分な回答例を見られなかった場合は`INSUFFICIENT_RESPONSE_EXPOSURE`と記録し、手法の否定とはしない。最低露出の目安を事前に決める（例：回答・終了の有効token8,192、完全回答128例）。実token長からこの条件と上限が両立するか、生成後・学習前に確認する。

全て元のpilot/campaign token・時間・disk上限の残量以内とする。名前を変えて累積資源をリセットしない。teacher生成・teacher forward・student入力・loss有効token・activation再計算・診断replayを区別して数える。

長い全語彙teacher cacheを無条件にディスクへ書かない。旧artifact80.49GiB/120GiBの残量を先に確認し、newstate/cache/export/atomic一時領域を見積もる。旧成果物を自動削除しない。予算不成立なら、boundedなオンラインteacherと逐次exportで解決するか、具体的な不足として停止する。

新runでは初めからrolling checkpoint（latest＋previous）と少数の固定milestoneだけを保存する計画を登録する。8更新ごとの復旧保存を全世代の複製にしない。本計画で新規作成したrun内の固定名へのatomic更新に限定し、旧run・既存未追跡物の削除や整理はしない。各世代のstep/hash/token/cursorは軽量ledgerへ残す。枝共通のimmutable baseは参照して共有し、BF16全体やcacheを枝ごとに複製しない。オンラインteacherは既存の低メモリ切替経路を使い、BF16 teacherとstudentの同時全常駐を仮定しない。

### C5. screenの判定

checkpointsは事前登録したtoken終点で比較する。選択用heldの以下を併記する。

- 教師prefix上の回答・終了NLL、full KL、top1一致。
- free-runningのteacher回答列一致率、終了率、誤答/書式/collapse内訳。
- held英日PPL。
- F/Uの符号変更・勾配・runtime/資源。

局所MSEやKLだけでwinnerにしない。正式devはscreen終点の各枝1回まで、継続winner終点のfresh2回までを原則とし、正式devの期待回答を用いたcheckpoint微調整を行わない。基準を下げない。

4枝を全て回せない場合、未実施枝を明記する。比較結果を捏造して「R1-Uが最適」としない。

## 7. Phase D — 有望枝のhard-only回復

screen前に継続判定を登録する。例：選択用heldでfree-running教師一致が少なくとも2例増え、回答NLLも下がり、英日PPLが既存BF16のゲート範囲を維持し、collapseが増えない枝を候補とする。同程度なら資源の小さい枝を優先する。2例は探索の進行基準であり、正式成功の基準ではない。

条件を満たす枝がなければ無条件に学習量を増やさない。§8の診断に進み、screenの失敗をそのまま保存する。

有望枝は、既存上限の残量内で **追加最大2^20 student non-pad token** のhard-only適応を計画する。1,024更新という回数だけを目標にしない。実行前に実系列長、回答token数、epoch、teacherコストを算出して更新上限も設定する。全train一周をしたか、何周か、同じ例の反復かを明記する。

μ/scale/threshold/A/Bのtrainabilityとlossを途中で黙って切り替えない。一般文PPLを保持した最良の生成checkpointを選択用heldで保存する。正式devのPPLを上回っても指示やcollapseが不合格ならFAIL_QUALITY。

## 8. 条件付きの分岐（全部を一度に混ぜない）

### D1. 教師prefixは改善、free-runningだけ悪い

GKD型のstudent-prefix蒸留を追加のmatched ablationとする。主案はresponse batchの25%をstudent生成prefix、残り75%をteacher prefix。一般文replayは維持する。

student生成はno-gradで行い、同じprefixを固定BF16teacherへ与えてfull KLを計算する。studentが間違って生成したtokenを、正解としてCE強化しない。入力をstudent由来にすることと、targetをstudent由来にすることは別である。任意prefix上のteacherも事実上の正解を保証しないため、teacher回答のアンカーを残す。

この分岐はoff-policy R1と同じtoken予算で比較し、teacher/studentを同時GPU常駐させる前に資源計画を立てる。TRLの現在のGemma推奨attentionを無断導入せず、既存の安定eagerを使う。

### D2. Uでも少数の独立train回答をfitできない

まず16程度の分離された簡単なtrain例で、A/Bと量子化変数の勾配、EOS/回答mask、正規化、scale範囲、surrogateを調べる。このoverfit診断の成功をdev成功と呼ばない。

それでも表現・最適化の不足が示唆される場合だけ、rank8→16/32またはblock-coordinate更新を別案にする。rank追加時はA/Bのゼロ拡張等で初期Vとhard forwardが旧状態と一致するようにする。memory都合で一部層のみを更新したら、その予定範囲と全205への巡回計画を記録する。最終forwardの205三値は維持する。

rank拡張も不足なら、dense latentを学習時だけ使用する別実験が候補になるが、full205のmemory/optimizer計画と固定最終形式の検査が必要。いきなり推論時BF16 residualや複数tritの和へ変更しない。

### D3. 正式devで書式・停止だけの問題が示唆される

既存scorerを緩めず、train由来の広い書式・終了例で改善を検証する。常に同じ短い回答やEOSを出すようにしてcollapseだけ消す方法は禁止。max_new_tokens、stop list、parseルールをcandidateだけ変更しない。

## 9. 保存・最終判定

1. 全205のhard codes（int8）・FP32非負scaleを確定し、名前・shape・G128・符号集合を検査する。
2. source/template/generation configは固定したものを使う。対象外783 tensorのhash不変を確認する。
3. A/B・中心・閾値・連続masterを読まないfresh processへ渡す。BF16側残差やLoRAを推論へ残さない。
4. 少なくとも2独立exportでmanifest一致、2fresh devで全回答token・指標を照合する。
5. 正式devは元の全ゲートで判定。PPL改善や正のcompositeを指示不合格の代わりにしない。
6. seed43/44でrepairを反復した場合、共通base1024からの**repair-stage seed検査**と明記する。元BF16から全工程を独立再実行していないなら、全pipelineのseed再現とは呼ばない。
7. final_testは、dev合格、candidate/recipe/seed規則凍結、artifact/runtime合格、別途の明示許可がそろうまでaccess0を維持する。

## 10. 次の報告へ必ず含めるもの

Markdownの集計だけでなく、次回こちらでも原因を追えるよう、軽量な証拠をまとめる。モデル本体や数十GiBのcacheをユーザーへ無理に共有させない。

```text
FINAL_REPORT.ja.md
RUN_MANIFEST.json
TRAINABLE_PARAMETER_AUDIT.json
DATA_AND_MASK_AUDIT.json
GENERATION_DIAGNOSIS.json
  (64問のraw/parsed/token/stop、診断と正式判定を分離)
RESPONSE_HELD_METRICS.json
ARM_COMPARISON.json
RUNTIME_REPLAY_REPORT.json
ARTIFACT_REPORT.json
FRESH_RELOAD_REPORT.json
RESOURCE_LEDGER.json
FINAL_TEST_STATUS.json
source_archive/ (今回の変更コードとhash、秘密情報を除く)
```

各枝の初期hard hash、train/heldのhash、実更新数、student非pad token、有効回答token、teacher自己生成completion token、teacher forward token、再計算量、時間範囲、peak allocator、diskを記録する。学習seedとfresh process反復を分ける。

報告は次の4項目を先頭に置く。

```text
実装・runtime：PASS/FAIL/未実施
全205保存：PASS/FAIL/未実施
固定dev品質：PASS/FAIL/未実施
最終test：SEALED/許可済み実測 (access数)
```

失敗なら、試した介入と未実施介入、どの仮説が弱くなったか、次に必要な観測を正確に書く。「次に必ず成功する」「全層ternary成功」と根拠なく宣言しない。

## 11. この計画の根拠

同梱 `Research_Report.ja.md` を参照。特に、(1) 現在の失敗はPPLではなく指示・collapse、(2) teacher completion0、(3) A/B凍結、(4) 固定latentではgroup内の符号選択順序が変えられない、(5) token平均KLとgreedy系列一致は別、という5点に基づく。

G128=8,385という組合せ上限は、固定latent・group共通の正のscale/thresholdを仮定した符号列の上限で、精度や能力の限界を主張するものではない。学習中にVを変える目的はその固定順序を開くことであり、推論時の保存形式は変えない。

最終的な目的は、**再現可能な全205 hard ternaryモデルが、元の品質ゲートを本当に通ること**である。
