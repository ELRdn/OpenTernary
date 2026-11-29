# Codex6Sol向け追記指示：全205共同学習の再開不一致を切り分ける

**版:** R1-GLOBAL-T3-DIAG v1  
**作成日:** 2026-09-26  
**目的:** 新しい量子化方式の探索ではなく、停止中の共同学習campaignの実行・再開同一性を診断し、原因に対応した最小修正を検証する。  
**位置づけ:** 原計画R1-GLOBAL-T3への診断用補足。品質合格を保証する指示ではなく、研究停止を自動解除する指示でもない。

## 0. 権限と作業範囲

説明書や本書の添付だけでは、学習worker・毎時automationを再開しない。ユーザーが診断の実装・実行を明示的に依頼した場合に限り、下記の短い独立診断を実施する。元campaignの停止marker、checkpoint、final_testの封印は維持する。

診断は元checkpointの読み取り専用コピー／別出力先で行う。元ソース、既存成果物、データ、未追跡コード、仮想環境を削除・上書き・自動Git追加しない。commit/push/release、パッケージ全体更新、OS変更、クラウド課金、GPU設定変更は本指示の対象外。GPUの二重起動を避け、ユーザー所有の他プロセスを勝手に停止しない。

## 1. 説明書から確認できる現在地

以下はアップロードされた`OPEN_TERNARY_GUIDE.ja(1).md`の記述に基づく。生ログと実装コードの独立検証済み結果ではない。

| 項目 | 報告された状態 |
| --- | --- |
| 参照HEAD | `8f47d526a62015089a42f219aaf3cd077037ddfa` / `feat/calib-threshold` |
| 新campaign | `runs/gemma4-global-t3-20260926-001/` |
| 元モデル | `google/gemma-4-E2B-it-qat-q4_0-unquantized` |
| 固定revision | `6befbaca7398925921802abd1f277b495b78b738` |
| 対象 | 正準205投影。モデルの全パラメータではない |
| 主方式 | 固定された学習済みCayley回転、G128、roundの内側のrank 8補正、全モデル損失 |
| 損失 | 温度2のteacher top-64＋tail KL、next-token CE係数0.1 |
| データ | 新train 2,000文書、新dev 320文書。新final_testはaccess_count 0 |
| 短期hard候補 | scale-only 2更新、rank 8 8更新ともに新dev FAIL |
| 長いpilot | 更新1216、191,498 non-pad token、lambda約0.73、hard-only更新0 |
| 長いpilotのhard品質 | 当該checkpointのhard候補評価は未実施 |
| 停止状態 | `BLOCKED_RUNTIME_EQUIVALENCE` |
| 再計算差 | 更新1089〜1128でKL最大差0.1003、CE最大差0.1212、勾配norm最大差0.2763 |
| 一致したもの | 固定された回転後重み・初期符号・scaleの全205件、BF16の勾配付きforward |
| 最初の報告された差 | layer 0の`q_proj`出力 |
| FP64診断 | 切り出した回転は安定したが、全モデル別プロセス1更新はなお2種類。未解決 |
| 品質を通過した最大部分候補 | 以前の28/205。今回新たに28へ到達したのではない |

参照: 説明書§6.4、§8、§10。9月26日の研究コードと実験データにGit未追跡物があり、HEADのみでは再構成できない。

### 今回の結果から出してはいけない結論

- 全205共同学習が十分に完了し、方式全体が否定された。
- 長いpilotは1216更新したので、そのhard品質は表の8更新候補と同じ。
- rank 8の数字がscale-onlyよりわずかに良いので、低ランク補正の効果が実証された。更新数の異なる短期試験は、その比較を支えない。
- lambda約0.73は、205投影の73%が成功したこと、または最終品質の73%を回復したことを意味する。
- 再開不一致を直せば、モデル品質も必ず合格する。
- 原因はROCm、AMD GPU、FP32、Cayley回転、メモリ破損のどれかと確定した。

原計画の混合式をそのまま使っているか、実コードで確認する。原計画ではlambdaはBF16重みとhard再構成重みの学習用混合係数である。lambda<1は最終三値候補ではない。

## 2. 最初に保全・読取する一次記録

現在の作業状態を確認し、説明書のパスを実際の環境で解決する。GitHubのHEADに未追跡研究コードがあると仮定しない。

最低限の確認対象:

- campaign内の`FINAL_REPORT.ja.md`、`runtime_equivalence_audit.json`、`frozen_plan.json`、training metrics、checkpoint manifest。
- `src/openternary/research/global_ternary/`の実コード、および実際のtrain/evaluate/diagnosticスクリプトとテスト。
- checkpointに保存された学習変数、optimizer、scheduler、RNG、data cursor、累積token数、lambda、勾配蓄積状態。
- 既存の再開テストが何を比較したか。形状だけか、tensor値か、optimizer更新後かを明記する。
- 既存のrotation-only全205対照、共有K/V検査、teacher目的関数監査の結果。説明書に記載がない項目を合格と推定しない。

未追跡コードは、許可された診断ディレクトリ内に必要な小さいソースのコピーとファイルhashを保存して固定する。`.venv`、HF cache、巨大モデル、データ全体をコピーしない。パス、ファイルサイズ、SHA-256を持つmanifestを作り、既存コードを変更しない状態でも再現に必要な版を識別できるようにする。

## 3. 診断の中心：同じ「一更新」を再生する

最初から40更新のloss差を追い直すより、最初に差が出る一更新を固定する。前段のわずかな差が累積した場合と、同じ状態から直ちに差が出る場合を分ける。

### 3.1 一更新の再生用データ

利用許可されたtrain/devから、実際に差が出た入力を一つ選ぶ。final_testは使わない。checkpointのoptimizer更新境界から始め、比較前の状態を明示する。

以下を固定・比較する:

- token IDs、attention mask、position IDs、loss mask、teacher cache内容とtoken位置。
- 学習中の全A/B/scaleと固定U0・回転。初期符号が同じだけでは、学習後状態の一致を証明しない。
- U0が固定か学習対象か、実際に`requires_grad`が立つ変数一覧。説明書の「小数部分」の表現から仕様を推測しない。
- optimizerのparam-name対応、moments、step counter、param groups、learning rate、scheduler。
- Python、NumPy、PyTorch CPU/GPUのRNG状態、専用Generator、data sampler/cursor。
- autocast、train/eval、attention実装、activation checkpointing、cache、compile、streams、device placement。
- 勾配蓄積途中ならgrad bufferとmicrostep。原則として比較開始を更新境界にする。
- lambdaとその更新タイミング、累積non-pad token、温度とCE係数。

tensorの値だけでなくshape、dtype、stride、storage offset、deviceも記録する。ポインタのアドレスが違うこと自体は値不一致ではないが、配置による実行経路の違いを探る診断情報にはなる。

### 3.2 比較の階段

| 比較 | 調べる範囲 |
| --- | --- |
| 同一プロセス、同一状態・RNGに毎回戻して再生 | 実行自体の揺れと状態の副作用 |
| 同一プロセスでserialize/reloadして再生 | 保存対象・再読込処理の欠落 |
| 別プロセスで同じ保存状態から再生 | プロセス初期化、runtime、カーネル、配置依存 |
| 連続10更新と、5更新＋保存終了＋別プロセス5更新 | 中断再開経路全体 |

同じプロセスでも毎回optimizerを進めながら比較した結果を「同一状態の再生」と呼ばない。まずforwardだけ、次にbackward、最後にoptimizer一更新へ進む。optimizerの前からforwardが違えば、optimizerだけを最初の原因として追わない。

## 4. layer 0 q_projを、演算の境界で分ける

以下は調査用の分解例。実コードの式・演算順序を先に読み、存在しない処理を勝手に想定しない。

```text
入力xと状態
  ├─ x → dtype変換 → xR → dtype変換
  └─ U0, A, B → BA → Z → round/clamp → hard codes
                    ＋学習scale → hard再構成重み
                    ＋lambda混合 → 実効重み → dtype変換
最後のLinear演算 → q_proj出力
```

各境界で、値の一致、不一致要素数、最大絶対差、relative L2差、最初の相違indexを記録する。CPU/GPU、異なるdtype、異なるBLAS実装の結果へbitwise一致を無条件に要求しない。比較は同一recipeの反復と、別recipeの数値参照を分ける。

分岐の例:

- 入力xが既に違う → より上流へ戻る。q_projで初めて観測しただけで、q_projが原因とは限らない。
- x・Rが一致、xRから違う → 回転演算、そのdtype・ストリーム・backend・配置を調べる。
- A/Bが一致、BAから違う → 低ランク積の演算を切り出す。
- Zの微小差からcodesが違う → 丸め境界と誤差伝播を調べる。
- codesが一致して実効重みが違う → scale、lambda、キャッシュ、castを調べる。
- 回転後入力と実効重みが一致、最後のLinearだけ違う → その行列演算のkernel、backend、workspace、strideを調べる。
- forward一致、backward不一致 → checkpoint再計算、surrogate、共有状態、勾配集約を調べる。
- 勾配まで一致、更新後だけ違う → optimizer状態・実装・parameter対応を調べる。

### 丸め境界を必ず区別する

対称三値のround/clampでは、正規化値が+0.5または-0.5をまたぐと符号が変わる。たとえば0.49999994と0.50000006は近いが、丸め後は0と1になる。この例は数学的な説明であり、今回その現象が起きた証拠ではない。

実際のZについて、±0.5までの距離と反復時の差を比較する。codesが違わない場合は「閾値をまたいだ」と結論しない。符号一致とactivationの数値差を混同しない。

## 5. runtimeの切り分けは一要因ずつ

### 5.1 計測が問題を隠さないか

過剰なCPU hash・同期・ログ追加で挙動が変わる可能性も検査する。詳細tracing版と、通常経路に近い最小tracing版の両方を残す。同期を入れて数回一致しただけで解決宣言しない。必要なコピーの完了と保存tensorの不変性は必ず確保する。

### 5.2 activation checkpointing

これは学習状態の保存checkpointとは別物である。メモリ節約のためにbackward中でforwardを再計算する機能なので、共有辞書、lambda、cache、hook、転送中buffer等を介して最初と違う計算にならないか調べる。

同じ小さい入力と同じ状態で、checkpointingの有無のforwardと主要勾配を比較する。VRAM不足なら最小部分へ切り出し、通常経路での未確認事項を明示する。共有K/Vを削除・detachして一致させても元モデルの正しさを証明しない。

PyTorchのcheckpoint `determinism_check`の既定検査は、公開文書上はshape/dtype/deviceの検査であってtensor値全体の一致検査ではない。インストール済み実装でも内容を確認し、当該検査が通っただけで数値一致としない。[S3]

### 5.3 ROCm／行列演算

実際に使われたtorchビルド、ROCm、GPU、BLAS provider、実行kernel、autocast／reduction設定を記録する。`torch.use_deterministic_algorithms(True, warn_only=False)`は診断用に使用できるが、設定したこと自体を再現性の証明としない。[S1]

rocBLASの公開文書では、同じGPUアーキテクチャ・バージョン・handleあたりの単一ストリーム・atomic無効等がbitwise再現性の条件として挙げられる。`ROCBLAS_DEFAULT_ATOMICS_MODE=0`はdefault設定でありAPI側が上書きしうる。さらにPyTorchの該当演算が実際にどのproviderを使っているかは別途確認が必要。環境変数を一つ追加して「直ったはず」としない。[S4]

backendやprecisionを変える診断は、独立した診断recipeとして記録する。元campaignの設定を黙って変えない。変更版を採用する場合は新execution identityと同条件BF16対照が必要。異なるbackend同士のbitwise一致を要求しない。[S2]

FP64は参照手段の一つにとどめる。報告ではFP64回転でも全モデル一更新の不一致が残ったため、全体のFP64化を既知の修正として扱わない。

## 6. 「不一致」の意味を測定可能にする

次を分けて報告する:

1. 保存・読込する符号、scale、学習状態の値の同一性。
2. 同一環境・同一recipeでの数値計算の再現性。
3. 学習の別seed間での品質の再現性。
4. BF16参照とのモデル品質合格。

これらは別の条件である。報告のKL差0.1003、CE差0.1212、勾配norm差0.2763は、元の値、正規化方法、発生step、差の累積有無がないと実質的影響を判定できない。

既存の再開同一性ゲートを、この診断で勝手に緩めて通過させない。数値的に説明可能な差であることを示せた場合でも、許容誤差付きの別契約を提案することと、既存ゲートを通ったと宣言することを区別する。差を見た後でその差を包むように閾値を拡大しない。

## 7. 実験の予算と停止

診断の初期上限は、独立プロセス12回、診断用optimizer更新は合計64回以内を提案値とする。これは元campaignを64回再開する意味ではない。実施前に既存ユーザー予算・GPU空き・ディスクを確認し、より小さい許可範囲があればそちらを優先する。

最初の一更新すら比較の前提を満たせない場合は、先に保存状態の不足を解決し、残りの全モデル更新を消費しない。データ・状態・短い再生がないのにパラメータ探索へ進まない。

## 8. この診断の完了条件

次のいずれかを、数値と保存物で報告する。

- `DIAGNOSIS_INPUT_STATE_MISMATCH`: 同じつもりの入力／学習状態に差を発見。修正と再生結果を示す。
- `DIAGNOSIS_OPERATOR_LOCALIZED`: 同一入力から差が生じる演算を特定。通常経路での再現条件と最小再現例を示す。
- `RESUME_REPLAY_VERIFIED`: 最小修正後、通常経路でforward・backward・一更新・中断再開の既存契約を満たした。
- `BLOCKED_RUNTIME_EQUIVALENCE`: 未解決。否定できた原因と残った原因、予算内で得た証拠を示す。

`RESUME_REPLAY_VERIFIED`は「205投影の品質合格」ではない。この時点でも本学習の停止markerとfinal_test封印は維持し、再開判断に必要な情報を返す。

修正後に正式な学習再開が承認された場合も、lambda=1のhard-only区間を経た保存候補のdev測定が必要。修正により数値recipeが変わった場合、既存checkpointからの継続可否と新run identityを明示する。過去と同じ厳密な軌跡を再現したと偽らない。

## 9. 次回の報告物

巨大な重みやデータを共有せず、まず以下を一つの小さい診断パッケージへまとめる。

```text
DIAGNOSIS_REPORT.ja.md
source_manifest.json
execution_manifest.json
replay_state_audit.json
first_divergence.json
fresh_process_replay_results.json
continuous_vs_resumed_results.json
training_progress_summary.json
minimal_reproducer/                 # 作れた場合のみ
source_patch.diff                   # 変更した場合のみ
untracked_research_sources/         # 必要な小さいコードとテストのみ
```

`training_progress_summary.json`には、既存ログから更新数・処理token・lambda・hard-only更新数・trainのKL/CE・実測済みhard-dev結果・未測定項目を抽出する。1216checkpointのhard品質が未測定なら`not_evaluated`。空欄を0や前の8更新の値で埋めない。

最初の一文は「何が一致しなくなり、どこまで原因を特定したか」。新方式、GPU買い替え、学習増量の提案は、今回の診断結果から必要性が示された場合にだけ別節で述べる。

## 10. 参照資料と取得範囲

### ローカル資料

- **G26:** `OPEN_TERNARY_GUIDE.ja(1).md`、基準日2026-09-26、特に§6.4・§8・§10。
- **P25:** `Codex6Sol_Gemma4_Ternary_Next_Move_20260925.ja.md`、特にStage 1、§8.6〜8.7、保存再読込と最終test契約。

本追記の作成時、G26/P25の本文は確認した。一方、9月26日の未追跡研究実装、campaignの生JSON、checkpoint本体はこの添付に含まれておらず、原因確定もローカルGPU再現も行っていない。

### 外部の一次資料（2026-09-26確認）

- **S1:** PyTorch 2.13, Reproducibility  
  https://docs.pytorch.org/docs/2.13/notes/randomness.html
- **S2:** PyTorch 2.13, Numerical accuracy  
  https://docs.pytorch.org/docs/2.13/notes/numerical_accuracy.html
- **S3:** PyTorch 2.14, torch.utils.checkpoint  
  https://docs.pytorch.org/docs/2.14/checkpoint.html  
  公開文書の注意点を参照した。今回のtorch 2.13.0+rocm10.0.0への適用はインストール済みコードでも確認すること。
- **S4:** AMD rocBLAS, Design and usage notes  
  https://rocm.docs.amd.com/projects/rocBLAS/en/latest/conceptual/rocblas-design-notes.html  
  閲覧版はrocBLAS 5.5.0。実験環境の実ライブラリ版・providerの一致を仮定しない。

これらは診断方法の根拠であり、今回の不具合の原因を特定した報告ではない。
