# Gemma 4 回転なしCAT-Q型三値化 campaign報告

更新：2026-09-26T22:17:21+09:00。実験ID：`gemma4-catq-no-rotation-20260926-001`。

**判定：FAIL_QUALITY。事前登録した1,024更新のpilotと、保存物の独立dev評価2回を完了した。** 全205の処理完了は、最終test合格やnative packed性能の証明ではない。

## 判定を分ける

| 項目 | 結果 |
|---|---|
| 研究実装と数学検査 | CAT-Q型G128、量子化内rank補正、hard forward、full KL、checkpointingを実装。関連数学テスト10件通過 |
| Runtime | 全205 no-quant BF16一致、独立更新、checkpointingあり/なしの1更新一致、連続10対別プロセス5＋5の全logits・損失・勾配・更新後hash一致 |
| 全205保存 | int8符号＋FP32 scale。独立書き出し2回のmanifest一致=True |
| 同一artifactの品質反復 | PASS_FRESH_RELOAD。64問の生成token列を含む照合結果は `FRESH_RELOAD_REPORT.json` |
| 固定dev品質 | FAIL_QUALITY。個別指標は下表 |
| 新final_test | 封印中、access_count 0。最終評価の許可は未取得 |
| 学習seed 43/44 | 未実施。今回のseedは42のみ |
| Native packed性能 | 未実装・未測定。今回の保存はint8、推論はBF16 fake quant |

## 固定契約と方式

ソースは `google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`。正準205投影、row-wise G128、回転なし、対称scale×三値符号。対象外重みは固定ソースを使う。中心・A/B・閾値は学習用で、deployment bundleには入らない。これは公開式・保存契約に基づく独自Gemma適応であり、未公開のCAT-Q公式trainerの再現とは呼ばない。

最初のA/B/CはAbsMean/rank8、CAT-Q型/rank8、CAT-Q型/rank64を各8更新・1,242 tokenで比較。held相対MSEは順に0.586366→0.579171、0.633748→0.603038、0.633748→0.602764。Bを主仮説の検証として18 windowへ展開した。Bを最良local枝として選択したとは言わない。Gemmaの通常full forwardを使い、studentへteacher K/Vを注入しない。

共同調整は中心・FP32 scale・閾値を全205で学習し、A/Bを凍結した。hard-forward、T=2 KL＋0.1 CE、AdamW lr 1e-4、seed42。T2 top64質量は一般文で英語約15%、日本語約17%。固定train4行でfull/coarse KLの大きな差を確認してfull KL枝を追加した。全語彙正規化を保ち、確率項を8192語ずつ計算する。崩壊原因をtail情報だけに限定していない。

## 独立保存物の新dev実測

BF16、eager、seed42、max_length128/stride64、thinking=false、greedy、num_beams1、max_new_tokens64。旧v4/v5とは別の新devであり、このcampaignの表を旧splitの数値と混ぜない。

| 候補 | 英語PPL | 日本語PPL | 指示 | collapse / 64 |
|---|---:|---:|---:|---:|
| BF16・対応する新dev | 949.591745 | 1,769.886862 | 40.6250% | 0 |
| 全window B | 142,256.417060 | 43,716,522.259536 | 0.0000% | 60 |
| coarse KL・8更新 | 32,161.639386 | 889,406.840116 | 0.0000% | 45 |
| full KL・8更新 | 24,603.494128 | 356,589.932163 | 0.0000% | 37 |
| full KL・128更新 | 2,927.493864 | 5,053.784062 | 0.0000% | 33 |
| full KL・1,024更新・fresh 1 | 854.839305 | 1,296.309906 | 4.6875% | 1 |
| full KL・1,024更新・fresh 2 | 854.839305 | 1,296.309906 | 4.6875% | 1 |

固定条件は英日PPL各BF16比1.02以下、指示低下2ポイント以内、collapseゼロ、composite > 0の全条件。64問で2問の差は3.125ポイントであり、丸めて通過させない。

- fresh 1: composite 0.020762449, passed=False
- fresh 2: composite 0.020762449, passed=False

128更新は8更新版から両PPL改善・collapseが37以下という事前の継続条件を満たした。1,024更新は登録した上限で終了した。収束や方式全体の限界を示したものではない。

## 処理量・資源・復旧

- Pilot：1,024更新、164,325 non-pad token。全てhard-only。
- Pilotのunique cache shard：1,024、unique input token位置：164,325。コーパス本文の完全な重複除去token数ではない。
- 校正cacheは2,028系列。pilotで0周＋1024系列を処理した。
- Window全体：22,356 token、hard-only 4,230。重複windowへの反復提示を含む。
- 主学習経路全体：191,649 non-pad token。Bの最初のwindowを二重計上しない。runtime診断用replayはこの値から除外する。
- Teacher自己生成completion：0 token。logit cache利用と自己生成回答の利用は別である。
- Pilotでは各更新でBF16教師forwardを再計算した。計1,024回、164,325 non-pad token。studentの提示量とは別計上で、teacher/student/activation再計算それぞれのGPU時間は未分離。
- Pilot経過時間：2.429時間。主最適化の更新時間合計：2.702時間。CPU待ち等を含み、純GPU kernel時間ではない。
- Campaign開始からの保守的wall time上限：6.106時間。資源内訳・計測範囲は `RESOURCE_LEDGER.json`。
- Pilot peak allocation：9,320,022,528 bytes。稼働campaign artifact：約80.490 GiB / 120 GiB。
- 上限：24 GPU時間/phase、無品質gate時80%停止、pilot 2^20・campaign 2^23 non-pad token。Ollama併用時の速度低下を記録し、ユーザー希望に従って併用した。

PC異常終了時には8更新の学習変数が保存済みだった。66/205で中断したhard exportを復旧し、既存66件の符号・scaleは完全一致。異常終了原因は未特定。以後は物理VRAM80% allocator上限、non-reentrant checkpointing、8更新ごとのoptimizer/RNG/cursor保存、別プロセスの1投影ずつのexportを使用した。export peakは514,769,920 bytes。WDDM実常駐量とallocator計測は区別する。

## 保存契約と評価系の確認

最終bundle manifest SHA-256：`fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`。保存サイズ：1,892,984,859 bytes。205の名前・shape・符号範囲・scale数・FP32 dtype・非負性・file hashを検査した。対象外783 parameter tensor、3,268,765,216要素の置換前後hashが一致。A/B・中心・閾値・学習用masterを読まないfresh processで推論した。

固定train英日2例のPPL集計を独立FP64 logsumexp−正解logitで照合し、最大平均NLL差5.44e-7、各非初期tokenの採点1回を確認。既定tokenizationとcache prefixも一致した。これは2例の採点検査であり、モデル実装全体の独立再現ではない。

## 未実施と次に必要な証拠

教師自己生成completionのmatched-data ablation、独立training seed43/44、新final_test、native packed性能は未実施。共有K/V領域はsliding-windowと全モデルで通したが、その領域だけのA/B/C比較は未実施。今回の新枝に旧v4/v5の独立回帰は行っていない。受入済みと扱わない。

次の仮説は、instruction/EOSの校正文脈、hard切替後の適応量、共同調整で凍結した低ランク変数の役割を分けて検証すること。rank不足、回転不足、ソースのQAT由来の性質のどれかを確定原因としない。旧Cayley campaignは更新1216の `BLOCKED_RUNTIME_EQUIVALENCE` を保持し、新recipeを旧障害の修復として扱わない。

Final testはdev合格、候補/recipe/seed群の凍結、artifact検査・実行安定性に加え、別途の明示許可がそろうまで封印を維持する。品質が未達のままtestを開いて候補を調整しない。

## 主な証拠

`RUN_MANIFEST.json`、`RUNTIME_CONTRACT_REPORT.json`、`CHECKPOINTED_RUNTIME_REPORT.json`、`ABLATION_REPORT.json`、`ARTIFACT_REPORT.json`、`FRESH_RELOAD_REPORT.json`、`RESOURCE_LEDGER.json`、`FINAL_TEST_STATUS.json`、`BF16_NLL_REFERENCE.json`、`BF16_TOKENIZATION_REFERENCE.json`、`TAIL_MASS_AUDIT.json`、`FULL_KL_PROBE.json`、`RECOVERY_EVENT.json`、`CODE_AMENDMENT_INSTRUMENTATION.json`。

コード・data・runにはGit未追跡物がある。HEADだけで再構成せず、source archiveとhashを合わせて確認する。commit/push、cloud課金、毎時automationの再開は行っていない。
