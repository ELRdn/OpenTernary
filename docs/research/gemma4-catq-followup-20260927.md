# Gemma 4 全205三値化：追加検証記録

**28対象候補の後日評価（2026-09-30）:** 旧v4/v5で通過した別系統の保存済み28/205候補を[BOS付き全文new-devで再評価](../../runs/gemma4-bos-saved28-20260930-001/FINAL_REPORT.ja.md)した。英日PPLとcompositeの固定ゲートは不合格。本文の全205追加4候補の判定は、旧BOSなし方式による当時の記録として保持する。

**後日のPPL測定訂正（2026-09-27）:** 本文の生テキストPPLはBOSなしの旧方式であり、[BOS付き全文再評価](../../runs/gemma4-bos-matched-20260927-001/full_document_v3/FINAL_REPORT.ja.md)の数値とは比較しない。再評価済みはBF16、親1,024更新、R1-U 512更新、GGUF Q4_K_M。その他の追加枝と旧v4/v5は新方式で未評価。元の品質判定は履歴として保持する。

更新日: 2026-09-27（日本時間）。**登録した追加検証を実行済み。全205の品質判定はFAIL_QUALITY。**

対象指示は[Research_and_Codex_Prompt.ja.md](../OpenTernary_NextStep/Research_and_Codex_Prompt.ja.md)の付録。ユーザーが貼り付けた指示と本文の一致を確認し、未検証項目を新しいrun `gemma4-catq-followup-20260926-001` に記録した。

固定ソース、G128、正準205投影、追加回転なし、int8符号＋FP32 scale、BF16 eager推論を維持する。元の[no-rotation campaign](gemma4-catq-no-rotation-20260926.md)を親実験とし、資源予算は累積する。旧Cayley枝の停止、封印したfinal_test、PAUSEDのautomation、Ollamaとの併用も維持する。

## 指示の達成状況

|指示の項目|この追加検証で確認できたこと|残る範囲|
|---|---|---|
|Phase A：監査|実際のoptimizer checkpointで615学習tensorと状態バイト数を照合。親実験の独立BF16 NLL・tokenization監査を参照。新dev BF16の再測定はPPL集計・64回答hashが前回と完全一致|旧BF16レポートには回答token列がなく、そのtoken列自体の一致は未確認|
|Phase B：量子化数学|production softのgradcheck、境界、rank0の中心固定、非有限値・exp overflow/underflow拒否等、関連26テストPASS|別のdtype・compile方式は未検証|
|Phase C：runtime|新runnerで連続10更新と別プロセス5＋5更新のlogits、損失、615変数の勾配・更新が完全一致|電源断の障害注入は未実施。旧Cayleyの不一致は未解決|
|Phase D：A/B/C|共有K/Vを含む12〜15層と、producerがwindow外の16〜19層で計6枝・各8更新を完了|60 epochやrank収束は未検証。外部producerは凍結BF16の診断|
|Phase E：全window|親実験で18 window・35層・205対象のhard保存済み|window終了時の品質は不合格|
|Phase F：data|同じ32のtrain親・各24,576入力tokenで、通常文脈とBF16自己生成文脈を比較。両枝の独立評価2回が完全一致|両枝ともFAIL_QUALITY。異なる生成配合・長期収束は未検証|
|Phase F：全モデル|親実験のseed42と追加seed43/44が各1,024 hard更新完了。43/44の独立評価も各2回一致|全候補FAIL_QUALITY。全工程を別初期化seedで反復した検証ではない|
|保存契約|親の1,024更新候補は元205対象tensorを一度も読まず再構成。追加4候補のhard bundleとfresh-process反復が通過|int8＋FP32 scaleであり、native packed推論は未実装|
|品質・最終受入|元候補の旧v4/v5回帰を実行し、両方FAIL_QUALITY|全205品質合格、未開封final_test、全工程複数seed、native packed性能は未達|

詳細はrun内の[達成状況表](../../runs/gemma4-catq-followup-20260926-001/COMPLETION_MATRIX.ja.md)、[最終報告](../../runs/gemma4-catq-followup-20260926-001/FINAL_REPORT.ja.md)、[成果物・判定の照合](../../runs/gemma4-catq-followup-20260926-001/FINAL_DELIVERY_VALIDATION.json)を参照する。

## 教師生成文脈の比較

|新devの候補|英語PPL|日本語PPL|指示正答|collapse / 64|固定ゲート|
|---|---:|---:|---:|---:|---|
|対応するBF16|949.591745|1769.886862|26/64（40.625%）|0|参照|
|親実験：1,024更新|854.839305|1296.309906|3/64（4.6875%）|1|FAIL_QUALITY|
|通常文脈・追加178更新|914.929641|1123.057783|5/64（7.8125%）|1|FAIL_QUALITY|
|BF16生成文脈・追加185更新|1338.845130|2043.305858|5/64（7.8125%）|0|FAIL_QUALITY|

両枝は同じ親実験の1,024更新状態から開始した。英語/日本語×一般文/QAの4区分で、各8親・各6,144入力tokenを使う。32親に対する教師の生成は774 token、EOS率68.75%。QAはthinking=false、greedy、最大64 token。実際に出たEOSを保持し、生成列の切詰めや人工的なEOS追加はしない。教師回答は挙動を学ぶ対象であり、正解とみなさない。

入力token数は一致するが、損失対象tokenは通常文脈4,803、生成文脈4,013、更新数は178対185で異なる。この固定した小規模比較では生成文脈の指示改善を確認できず、英日PPLも対照より悪化した。教師自己生成文脈一般の有効性や最適配合を否定する結果とはしない。

近似重複監査はNFKCと先頭1,024文字の5-gram Jaccardを含む。生成前にqualityファイルのcalibration文へ近似一致した1親を固定順の次の適格親へ置換し、生成後には全文とcompletion単体を監査した。これはheld-out testへの漏洩を実証したという意味ではない。新final_testの本文にはアクセスせず、既存の分割metadataだけを参照した。

## 全モデル共同調整のデータ順比較

|学習順|更新|hard入力token|英語PPL|日本語PPL|指示正答|collapse|composite|固定ゲート|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|親seed42：cache順|1,024|164,325|854.839305|1296.309906|3/64|1|+0.020762449|FAIL_QUALITY|
|seed43：shuffle|1,024|164,325|906.083581|1339.045038|3/64|0|−0.006576128|FAIL_QUALITY|
|seed44：shuffle|1,024|164,325|1027.241225|1304.228194|3/64|1|−0.044347219|FAIL_QUALITY|

3本とも同じseed42の全window終了状態を初期値にし、中心・scale・thresholdを共同調整した。A/Bは凍結。元のseed42だけはcache順で、43/44は同じ先頭1,024系列をそれぞれのseedで並べ替えた。**全工程の独立初期化3seedや、3本に同じshuffle手順を使った受入試験ではない。**

seed43はPPLとcollapseの条件を満たすが、指示とcompositeが不合格。seed44は英語PPLもBF16比1.02を超える。指示正答は3本とも3/64で、対応するBF16の26/64を大きく下回る。

1,024系列には1,011種類のrow IDしかなかったため、実際の非padding token配列をCPUで追加監査した。1,024系列はすべて異なり、unique入力tokenは164,325。通常文脈と生成文脈は各32系列で、それぞれ4,953、4,605 unique入力token。異なる系列の共通部分や枝をまたぐ重複まで除いた数ではない。証拠は`UNIQUE_INPUT_AUDIT.json`。

## 共有K/Vとrank

実configでは共有consumerは15層から始まり、sliding producerは13、full producerは14。12〜15層canaryはstudent producerからconsumerへのtensor同一性と勾配接続を確認した。各枝はtrain8系列/held4系列、8更新・1,242入力token。Aは全更新hard、B/Cは6 soft＋2 hard（hard token235）。

|枝|初期held相対MSE|最終held相対MSE|
|---|---:|---:|
|A：AbsMean / rank8|0.489620499|0.481955826|
|B：CAT-Q型 / rank8|0.514227770|0.465449348|
|C：CAT-Q型 / rank64|0.514227770|0.466095939|

rank64の優位性や収束は確認できていない。初回Aは全forwardとprefix-onlyの2方式でVRAM上限に達し、どちらも0更新で終了した。その記録を保持し、未使用の凍結後半層をCPUへ退避した方式で再実行した。元のGemma forwardの局所prefixは通常full forwardと完全一致した。

producerがwindow外になる16〜19層でも、A/B/Cを各8更新・1,242 tokenで比較した。13/14層のproducerは凍結BF16のまま、同じstudent forwardで計算したK/Vを使う。教師stateの注入はなく、consumerへ渡すtensorの同一性を検査した。量子化済みupstream全体の追加学習を検証したものではない。

|外部producerの枝|初期held相対MSE|最終held相対MSE|更新時GPU allocated peak (GB)|
|---|---:|---:|---:|
|A：AbsMean / rank8|0.448081329|0.442850009|13.020|
|B：CAT-Q型 / rank8|0.467474185|0.444033735|8.586|
|C：CAT-Q型 / rank64|0.467474185|0.444224179|8.756|

B初回はVRAM80%上限で0更新停止した。backward用の保存tensorを元dtypeのままCPUに退避し、GPU演算は維持する別設定を登録した。既存の12〜15層Bとの8更新でloss・変数群ごとのgradient/update norm・最終学習変数hash・hard probeが完全一致した後、外部producerのB/Cを実行した。各勾配tensor全体は旧canaryに保存されていないため、その完全配列比較とは呼ばない。

最初の比較器は旧K/Vログにない層番号等3項目で停止した。既知の旧schemaだけ対応づける修正を5テストで検査し、保存済み結果を再監査して通過した。数値の一致条件は変えていない。`SAVED_ACTIVATION_OFFLOAD_GATE.json`の初回停止記録と、`SAVED_ACTIVATION_OFFLOAD_GATE_V2.json`の再監査を両方残した。B/CはAと保存中間値の配置が異なるので、この表から同一実装の速度・VRAM優劣は結論しない。

## 再現性と保存

新runnerはcheckpointを2スロットへ交互に保存し、最後に参照を更新する。元のhash固定コードを保存したうえで、有限値の検査を追加した別versionを使う。独立した10更新対5＋5の最終学習変数hashは `c1599ac092eaa616b6f7168c26c21763920bbbd7e5431fc59e94862a4b22b093`。

実際のoptimizer checkpointを調べ、615学習tensor、学習変数172,081,152 bytes、optimizer tensor 344,164,764 bytesを確認した。後者には各変数のscalar stepも含む。電源断の障害注入は未実施であり、通常の保存終了・別プロセス再開の一致と区別する。

対象重みを読まない再構成では、固定ソースのcontainer metadataは確認するが、元205対象tensor値の読取を禁止する。読取数0、学習状態読取0でlogitsと対象外783 tensorのhashが一致した。この検証は親の1,024更新候補に対して実施した。追加候補の通常loaderによる保存・再読込とは検証範囲を分ける。

追加4候補は、それぞれの独立評価2回でPPLの全集計、64回答のtoken列、対象外重みhash、bundle/source/data/protocol、model dtype/device、実行環境、評価実装hashが完全一致した。205対象の名前集合、int8符号域、G128のgroup数、有限の正FP32 scaleもloaderで検査した。attentionは固定した評価実装がeagerへ設定しており、既存protocol fingerprintに含まれると誤認しない。

## 旧v4/v5回帰

|split|BF16英PPL / 日PPL|候補英PPL / 日PPL|BF16指示|候補指示|候補collapse|
|---|---:|---:|---:|---:|---:|
|v4|1351.608967 / 1722.587492|1165.474179 / 1339.628922|37/64|6/64|0|
|v5|1272.394612 / 1427.769976|1126.640728 / 1228.476940|38/64|4/64|0|

対象は親の1,024更新候補。各splitのBF16もfresh processで再測定した。両splitで指示とcompositeの条件を満たさず不合格。v4/v5は既に開封済みであり、新final_testの代わりにはしない。

## 範囲と停止条件

今回の学習・canary・再現性検証は**389,826 / 400,000 non-pad token**、親実験との累積は**592,733 / 2²³ token**。稼働artifactは**約94.940 GiB**で、停止線96 GiB、上限120 GiB以内。4候補の学習wall合計は約4.433時間。共同調整のGPU allocated peakは約9.321 GB、CPU RSS標本の最大は約10.086 GB。RSSは更新時の標本であり、連続計測の最大値ではない。GPU workerは常に一つ、allocator上限80%とOllama併用を維持した。

全workerの終了、旧Cayley停止markerと封印状態のhash不変、final_testアクセス数0、automation PAUSED、元の固定実装21ファイルのhash不変を最終確認した。証拠は`FINAL_PRESERVATION_AUDIT.json`と`RESOURCE_LEDGER_FOLLOWUP.json`。OOMとmetadata比較の停止記録も保持した。

登録した追加検証はここで終了する。全205の固定品質ゲートは未達であり、残る約10,174 tokenと約1.06 GiBの停止線までの余裕では、60 epochのcapacity比較や全工程の独立複数seedとその保存を完了できない。これらの大規模な検証は、失敗原因を切り分ける次のrecipe・資源予算を固定してから行う課題として残す。final_testはdev合格、候補凍結、明示的な最終評価許可がそろうまで封印する。
