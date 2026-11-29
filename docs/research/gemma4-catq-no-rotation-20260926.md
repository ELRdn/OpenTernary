# Gemma 4 回転なしCAT-Q型三値化の実行記録

2026-09-26。実験IDは `gemma4-catq-no-rotation-20260926-001`。固定ソースの正準205投影を対象にした、CAT-Qの公開式・保存契約を参考にする独自Gemma適応である。

**後日のPPL測定訂正（2026-09-27）:** この記録の生テキストPPLはBOSなしの旧方式。保存済み親候補を同じ新devで[BOS付き全文再評価](../../runs/gemma4-bos-matched-20260927-001/full_document_v3/FINAL_REPORT.ja.md)すると、BF16英26.72/日43.80に対し親候補は英2319.83/日3123.71で大幅に悪化する。旧方式の「PPL改善」を現在の品質判断に使わない。旧実験結果は履歴として以下に残す。

**9月27日の追加検証:** [follow-up記録](gemma4-catq-followup-20260927.md)で教師生成文脈、共同調整の順序seed43/44、共有K/V、対象重みを読まない再構成、旧v4/v5回帰を追記した。追加4候補も新devで品質不合格。以下は親campaign終了時点の記録として保持する。

**1,024更新のpilotと独立dev評価2回を終了。品質判定はFAIL_QUALITY。** 全205のhard符号・FP32 scaleの書き出し2回と、PPL・64問の回答token列の反復は一致した。旧BOSなし方式では英日PPLが対応BF16より低かったが、BOS付き全文方式では大幅に悪化した。指示正答率4.6875%とcollapse 1件も固定ゲートを満たさない。旧方式の品質ゲートを通過した最大の既存部分候補は28/205投影。旧Cayley campaignの更新1216における停止状態は別に保持している。

## 固定条件

- ソース: `google/gemma-4-E2B-it-qat-q4_0-unquantized@6befbaca7398925921802abd1f277b495b78b738`。
- 正準205投影、row-wise G128、回転なし、対称 `scale × {-1,0,+1}`。
- 学習時は中心・scale・閾値と量子化内の低ランク補正を使用する。保存物にはint8符号とFP32 scaleだけを置く。中心を加算する再構成や推論時LoRAは使用しない。
- RX 9070 XT、BF16、eager attention、seed 42。品質評価は既存の新dev、max_length 128 / stride 64、thinking=false、greedy、max_new_tokens 64。
- 受入条件は英日PPL各BF16比1.02以下、指示正答率の低下2ポイント以内、collapse 0、composite > 0の同時達成。条件の変更はない。

## 短期比較と全205保存

最初の4層28投影について、同じ8 train系列、4 held系列、1,242 non-pad tokenで比較した。Aは全8更新がhard、B/Cは6 soft＋2 hard更新である。これは論文の60 epoch条件を再現した試験ではない。

| 枝 | held出力相対MSE・初期 | 8更新後 | hard-only token |
|---|---:|---:|---:|
| A: AbsMean、rank 8 | 0.586366 | 0.579171 | 1,242 |
| B: CAT-Q型、rank 8 | 0.633748 | 0.603038 | 235 |
| C: CAT-Q型、rank 64 | 0.633748 | 0.602764 | 235 |

3枝の28投影hard保存物は、学習変数を読まない別プロセスでheld出力とlogit probeを再現した。Bを主仮説の試験枝として選び、4層幅・2層移動を基本とする18 windowで35層を処理した。Bを最良のlocal MSE枝と主張するものではない。

全windowで処理したtokenは22,356、hard-only tokenは4,230。重複windowへの提示回数を含み、unique token数ではない。teacherは元BF16の出力、studentは量子化した上流を含む通常の全モデルforwardを使用した。共有K/V、PLE、mask等はGemma実装の経路を使い、teacher K/Vの注入は行っていない。

## 全モデル共同調整と新dev

window終了時の同一checkpointから、全205の中心・scale・閾値を共同調整した。A/Bはこの比較では凍結し、hard-forward、温度2のKL＋0.1 CE、AdamW lr 1e-4、8更新・1,242 non-pad tokenで比較した。

| 保存して独立評価した候補 | 英語PPL | 日本語PPL | 指示正答率 | collapse / 64 | 判定 |
|---|---:|---:|---:|---:|---|
| 対応するBF16 | 949.5917 | 1,769.8869 | 40.625% | 0 | 対照 |
| B・全window終了 | 142,256.4171 | 43,716,522.2595 | 0% | 60 | FAIL_QUALITY |
| top-64＋tail KL・8更新 | 32,161.6394 | 889,406.8401 | 0% | 45 | FAIL_QUALITY |
| full-vocabulary KL・8更新 | 24,603.4941 | 356,589.9322 | 0% | 37 | FAIL_QUALITY |
| full-vocabulary KL・128更新 | 2,927.4939 | 5,053.7841 | 0% | 33 | FAIL_QUALITY |
| full-vocabulary KL・1,024更新・fresh 1 | 854.8393 | 1,296.3099 | 4.6875% | 1 | FAIL_QUALITY |
| full-vocabulary KL・1,024更新・fresh 2 | 854.8393 | 1,296.3099 | 4.6875% | 1 | FAIL_QUALITY |

1,024更新後は英語PPLがBF16比で9.9782%、日本語が26.7575%低く、compositeは+0.020762449だった。指示正答はBF16の26/64問から3/64問へ減り、35.9375ポイント低下している。collapseもゼロ条件を満たさないため、全条件の同時達成を要求する固定ゲートは不合格。今回の処理量で方式の収束や限界を判断することはできない。

## 蒸留損失の監査

温度2でtop-64が覆う確率質量は、train一般文の採点位置で英語平均14.99%、日本語平均17.22%だった。残る約83〜85%の質量は一つのtailへ集約される。QAの回答採点位置では英語63.01%、日本語70.73%。

固定train 4行で元BF16の全語彙logitを再計算し、短期共同調整候補に対するfull KLとcoarse KLを比較した。英語一般文では8.7082対2.3731、日本語一般文では9.7000対2.5018だった。いずれも温度2の係数を含む値で、tail内部の差は約6.34 / 7.20 nats。teacher cacheのtop確率と再計算の最大差は約3.1e-5。

この観測を受けてfull KL枝を追加した。全語彙の正規化を保持し、確率項だけを8192語ずつ計算する。合成データで直接計算との損失値・student勾配の一致を検証した。この4行の監査だけで、品質崩壊の原因を損失へ限定したとは言えない。

## Runtime、PC再起動と復旧

通常のGPU `B @ A`では、全205のforwardが一致しても205件のB勾配が別プロセスで異なった。低ランク補正を一定順序の外積和で計算するrecipeでは、hard/softの独立更新と10更新対5＋5更新が一致した。quant-disabledの205 wrapperはBF16 logitsと完全一致した。

full KLの8更新と学習変数の保存後、hard書き出しが66件で中断した。ユーザーのPC再起動後に、保存済み学習変数から1投影ずつ書き出して205件を復旧した。既存66件は符号・scaleとも完全一致、復旧時のGPU peak allocationは514,769,920 bytesだった。Windowsには異常終了の記録があり、原因は特定していない。

再起動前のcheckpointingなし学習は、PyTorchのpeak allocationが約43.7 GBと物理VRAMを超えていた。以後の実行には物理容量80%のallocator上限を設定した。non-reentrant checkpointingを使用した1更新は従来経路とlogits・損失・615変数の勾配・更新後hashが一致し、peak allocationは約8.98 GBになった。

full KLでも連続10更新と5更新＋保存終了＋別プロセス5更新の全更新を照合し、logits、損失、全勾配、更新後hash、最終trainablesのhashが一致した。最大peak allocationは約9.32 GB。新しいrunnerは8更新ごとにoptimizer・RNG・cursorを保存し、hard exportは学習プロセス終了後に別プロセスで行う。

## Pilotの終了と未達事項

full KL factor-only pilotの上限を1,024更新として事前登録した。128更新・20,833 non-pad tokenのhard評価が継続条件を満たし、最終的に1,024更新・164,325 non-pad tokenを処理して正常終了した。全てhard-onlyで、2,028校正系列のうち1,024系列を一度ずつ提示した。全校正データ1周や収束を確認したものではない。

最終bundleを別プロセスで2回書き出し、manifest SHA-256 `fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`が一致した。保存サイズは1,892,984,859 bytes。int8符号＋FP32 scaleに、source/interface、学習条件、コード、教師cacheの追跡用hashを添えた。学習変数や元対象重みの残差は推論に使用しない。

同じbundleを読むfresh processの新dev評価2回は、PPL集計、64回答token列、回答文、対象外783 parameter tensor・3,268,765,216要素のhashが一致した。保存・再読込判定は`PASS_FRESH_RELOAD`、品質は2回とも`FAIL_QUALITY`である。元の128更新bundleと記録も保持した。

主学習経路の処理量は191,649 non-pad token、記録済みのruntime診断再実行は別に11,258 token。pilot経過時間は2.429時間、主最適化の更新時間合計は2.702時間。教師forward、転送、checkpoint再計算を含む時間で、純GPU kernel時間ではない。campaign開始から評価終了後の集計まで6.106時間、稼働artifactは約80.49 GiB。Ollamaとの併用はユーザーの希望に従って維持した。

固定train英日2例でBF16のPPL集計を独立FP64のlogsumexp−正解logitと照合した。平均NLL差は英語5.44e-7、日本語2.86e-7、各非初期tokenの採点が1回ずつであることを確認した。同じ2例では評価既定tokenizationと教師cacheのprefixも一致し、一般文には既定でBOSが追加されない。これは2例の採点検査で、モデル実装全体やデータ全体の独立再現を意味しない。

新final_testはaccess_count 0で封印中。教師自己生成completionを使うdata ablation、training seed 43/44、共有K/V領域だけのA/B/C比較、新枝の旧v4/v5独立回帰、最終test受入、native packed性能は未達である。次の検証候補はinstruction/EOSの校正文脈とhard適応量、共同調整で凍結した低ランク変数の役割。原因は未確定であり、今回のint8＋FP32保存とBF16 fake quant推論から2bit packed性能を主張しない。

## 証拠

- [最終報告書](../../runs/gemma4-catq-no-rotation-20260926-001/FINAL_REPORT.ja.md)
- [1,024更新・独立評価1](../../runs/gemma4-catq-no-rotation-20260926-001/pilot1024_new_dev_fresh_1.json)・[独立評価2](../../runs/gemma4-catq-no-rotation-20260926-001/pilot1024_new_dev_fresh_2.json)
- [再読込・64回答token列の一致](../../runs/gemma4-catq-no-rotation-20260926-001/FRESH_RELOAD_REPORT.json)
- [資源とtokenの集計](../../runs/gemma4-catq-no-rotation-20260926-001/RESOURCE_LEDGER.json)・[final_test封印状態](../../runs/gemma4-catq-no-rotation-20260926-001/FINAL_TEST_STATUS.json)
- [run manifest](../../runs/gemma4-catq-no-rotation-20260926-001/RUN_MANIFEST.json)
- [A/B/C比較](../../runs/gemma4-catq-no-rotation-20260926-001/ABLATION_REPORT.json)
- [初期runtime契約](../../runs/gemma4-catq-no-rotation-20260926-001/RUNTIME_CONTRACT_REPORT.json)
- [checkpoint経路の同一性](../../runs/gemma4-catq-no-rotation-20260926-001/CHECKPOINTED_RUNTIME_REPORT.json)
- [PC再起動後の復旧記録](../../runs/gemma4-catq-no-rotation-20260926-001/RECOVERY_EVENT.json)
- [full KL 8更新・新dev](../../runs/gemma4-catq-no-rotation-20260926-001/joint_fullkl_new_dev_fresh_1.json)
- [教師確率質量](../../runs/gemma4-catq-no-rotation-20260926-001/TAIL_MASS_AUDIT.json)・[full KL probe](../../runs/gemma4-catq-no-rotation-20260926-001/FULL_KL_PROBE.json)
- [pilot予算と継続条件](../../runs/gemma4-catq-no-rotation-20260926-001/PILOT_BUDGET.json)
- [128更新・hard新dev](../../runs/gemma4-catq-no-rotation-20260926-001/pilot128_new_dev_fresh_1.json)・[継続判定](../../runs/gemma4-catq-no-rotation-20260926-001/PILOT128_CONTINUATION_GATE.json)
- [全205 artifact検査](../../runs/gemma4-catq-no-rotation-20260926-001/ARTIFACT_REPORT.json)
- [BF16の独立NLL参照](../../runs/gemma4-catq-no-rotation-20260926-001/BF16_NLL_REFERENCE.json)・[tokenization照合](../../runs/gemma4-catq-no-rotation-20260926-001/BF16_TOKENIZATION_REFERENCE.json)
- [復旧後のコードhashとsource保存先](../../runs/gemma4-catq-no-rotation-20260926-001/CODE_AMENDMENT_RECOVERY.json)

コード・data・runにはGit未追跡物が含まれる。HEADだけでの再構成はできないため、runに保存したコードhash・sourceコピー・source/data識別を合わせて確認する。
