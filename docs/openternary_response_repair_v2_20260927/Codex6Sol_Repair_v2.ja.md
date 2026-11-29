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
