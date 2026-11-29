# Gemma 4 全205 response repair：200 GiB拡張後の実行報告

更新：2026-09-27 JST。旧`PREFLIGHT.json`の96 GiB停止は履歴である。ひろなおの指示によりartifact上限を200 GiB、品質ゲート未通過時の80%停止線を160 GiBへ変更した。token、時間、GPU worker、固定品質ゲートは変更していない。

| 判定項目 | 結果 |
|---|---|
| 実装・runtime | **部分PASS**。4枝の8更新smoke、Uの連続10対別プロセス5＋5、BF16/no-quant生成経路を実測。screen終点は未達 |
| 全205保存 | 親1,024更新checkpointからの独立再exportは205件・manifest hash完全一致。新しいrepair候補の保存は未実施 |
| 固定dev品質 | **未測定**。repair枝は選択用heldと正式devへ進む前に停止。親候補の既存結果はFAIL_QUALITY（指示3/64・collapse1） |
| 最終test | **SEALED**、access_count 0 |

## 実行結果

- 親学習stateから205投影を再exportした。manifest SHA-256は元と同じ`fd301464b99891cbc10ead5f3e9d180c1cea1c440a987dfc203eaa88c83d6ea7`。旧hard bundleの形式・源モデルを変えていない。
- 既存train親文書から英日各256件のrepair-trainと各64件のselection-heldを固定した。既存のtrain/dev/v1–v5重複監査をhashで参照。封印final本文は読んでいない。近似監査は言い換えの完全排除を保証しない。
- 固定BF16、eager、thinking=false、greedy、上限64で640件を生成した。train512件3,426生成token、held128件922生成token。全640件で実停止tokenを観測し、生成したtoken IDを直接保存。人手正解と教師回答の一致率は未採点。
- 既存train cache2,028系列の実maskを全件監査。226,307 loss有効位置。QA800系列では回答に加えて実停止token106と末尾template token107が各系列でloss対象だった。V1の末尾判定の誤りを訂正した`ACTUAL_MASK_AUDIT_V3.json`が正。
- train由来16例で、BF16と量子化無効の205 wrapperの生成token列は16/16一致。wrapperのfull forwardとcache逐次decodeはtop-1が16/16一致し、logit最大差は0.625。小さな差をバグと断定しない。

| arm | 実更新 / 予定 | student non-pad | 回答loss位置 | 平均更新秒 | peak allocator |
|---|---:|---:|---:|---:|---:|
| R0-F | 8 / 411 | 1,257 | 0 | 8.22 | 9,052,235,264 B |
| R0-U | 8 / 411 | 1,257 | 0 | 9.57 | 9,449,432,576 B |
| R1-F | 8 / 203 | 2,512 | 42 | 15.51 | 9,141,938,176 B |
| R1-U | 8 / 203 | 2,512 | 42 | 17.60 | 9,563,711,488 B |

F/Uは各R条件で初回logits hashとlossが一致。Uの両条件ともA/B計410 tensorに非ゼロの有限勾配が流れた。R0-Uの連続10更新と別プロセス5＋5は、数値行、学習変数、optimizer、RNGが完全一致した。これらは短いruntime証拠で、生成品質の改善を意味しない。

R1主screenを固定予算65,536 input tokenで凍結した時、回答loss有効位置は1,340、完結回答は203件の見込みだった。事前の最低露出8,192位置／128件のうち位置数が不足し、`INSUFFICIENT_RESPONSE_EXPOSURE`。この条件での失敗をR1手法一般の否定に用いない。全枝は終点に届いていないため、held指標・正式dev評価・winner選択を行っていない。

## 資源停止

親runと前followupの記録済み保守的時間は66,646.998秒。今回のworker区間は約1,276.5秒で、24時間/phaseの80%停止線69,120秒まで約1,196.5秒。実測から最短のR1-Fだけでも残り195更新に約3,024秒を要し、モデルロード・checkpoint・held評価は別に必要。全4枝の終点は時間枠に入らないため、追加学習を開始せず停止した。

現在の3 run稼働artifactは108,845,656,903 bytes、160 GiB停止線までは約62.9 GB。ディスクは十分で、今回の停止理由は**累積時間枠**。4枝smokeのstudent non-padは7,538 token、U runtime replayは3,350 token、計10,888 token。teacher forward、再計算、生成はこれに加算していない。Ollamaは併用を維持した。

## 未達と再開条件

2×2の65,536 token終点、selection-held指標、正式dev、repair hard bundleの2独立export・fresh2回、追加2^20 token、seed43/44のrepair再現、最終testは未実施。現在の旧dev合格条件は変更しない。formal devの期待回答をtrainへ戻していない。

再開には、累積時間の上限変更または別phaseとしての時間会計を明示的に固定する必要がある。さらにR1の8,192回答token目安と65,536 input token予算が現在の短答QAデータでは両立しないため、データ・露出条件を事前に再設計する必要がある。残存する4枝checkpointと親runは保持した。Git操作、旧Cayley marker、automation、final_testは変更していない。

証拠：`RUN_MANIFEST_V2.json`、`RESOURCE_AMENDMENT_200G.json`、`RESOURCE_LEDGER_V2.json`、`ARM_COMPARISON.json`、`REPAIR_SPLIT.json`、`SCREEN_SCHEDULE.json`、`ACTUAL_MASK_AUDIT_V3.json`、`GENERATION_PATH_PROBE.json`、`RUNTIME_REPLAY_REPORT.json`、`ARTIFACT_REPORT.json`、`FINAL_TEST_STATUS.json`、`source_archive/SHA256_V2.json`。

検査：response lossと既存full KLの4テストPASS、全新規scriptのpy_compile PASS。Ruffは6件の自動修正可能な指摘を残す。うちtrainer2件はcheckpointに固定したscript hashを維持するため変更していない。新しい学習段階の品質・最終成果物は受入未達である。
