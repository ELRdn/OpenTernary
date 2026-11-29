# Qwen3 ternary実験：Claude・他エージェント向け引き継ぎ

更新日: 2026-10-22 JST。対象は `qwen3-iq3-ternary-001`。Gemmaの別実験とは分ける。

## 最初に理解すること

この24時間実験は**終了済み**。元の期限を維持して `NOT_ACCEPTED_DEV` で終了し、heartbeat `qwen3-ternary-24` は `PAUSED`。2026-10-22 20:34 JSTにも対象Pythonプロセスがないことと停止設定を確認した。引き継ぎは再学習の許可ではない。

- 作業場所: `D:\VibeCoding\OpenTernary`
- 実験ルート: `E:\OpenTernary\runs\qwen3-iq3-ternary-001`
- 比較元pilot: `E:\OpenTernary\runs\qwen3-06b-gguf-pilot-20261020-001`
- 学習・選択締切: 2026-10-22 03:58:21 JST
- 全体締切: 同日07:58:21 JST。延長しないことがユーザー決定済み。
- Guilduo記録先: `[OT-01] OpenTernaryのPPL悪化10〜15%を競合方式と比較する`
- Quest ID: `quest-ef0a9afa-84b4-4c53-af7b-943545dc5280`。未完了の比較・判断タスクとして扱う。

同日20:37 JST、上記タスクへ結果要約・本資料のパス・次アクションを保存し、再取得して確認した。元の予定・期限・担当者・完了条件は変更していない。Guilduoのメモは180文字上限のため詳細は本資料と最終報告を参照する。保存確認は実験ルートの `handoff-guilduo-record.json` に記録。

## 読む順序と証拠の優先度

1. この資料で状態と制約を確認する。
2. 実験ルートの `FINAL_REPORT.ja.md` と `FINAL_RESULT.json` を読む。
3. `CAMPAIGN_RESULT.json`、`resource-limit-confirmed.json`、`final-runtime-state.json` で終了根拠を確認する。
4. `completed-06b-seed42-native-summary.json`、`legacy-target-06b-seed42-replay.json`、`current-native-comparison-v1.json` で数値と入力hashを確認する。
5. 実装を調べる場合は [研究記録](qwen3-iq3-ternary.md) と下記の対象コードを読む。変更前にルートとdocsの `AGENTS.md`、指定の設計文書にも従う。

終了時の `campaign-progress.json` は最終stageの `RUNNING` を残す。終了判定には**新しいCAMPAIGN_RESULTと実プロセス**を使う。研究記録の過去の「実行中」「未評価」は当時の履歴であり、現在状態ではない。

`FINAL_RESULT.json` の `evidence_sha256` にある9ファイルは20:34 JSTの資料更新時にも一致を再確認した。44入力ファイルの照合と8.6GB checkpointの照合は終了前の確認記録があり、今回はモデル評価・checkpoint再ロード・全モデル再hashをしていない。元の最終成果物は変更しない。

## 確定した結果

| 条件 | 実測・判定 |
| --- | --- |
| 0.6B旧診断の300MiB/PPL38.64条件 | **単一seedで達成**。seed42、事前選択best=750更新、314,213,152 bytes=299.6570129394531 MiB、JA PPL28.649033357081 |
| 旧診断の独立再測定 | 別nativeプロセスで全スコアJSON完全一致。モデル・IDs・scorer SHA256も一致 |
| 独立IQ3_M品質 | **不合格**。0.6Bの750/800/1000更新候補すべてPPLゲート失敗 |
| 複数seed | seed42のみ。43/44未実施。各モデル最低2成功seed条件は未達 |
| 1.7B訓練後転用 | **未検証**。100 soft-ramp更新で期限停止。採用には450更新以上が必要 |
| final test | 未開封、候補評価0件。合格不足による停止 |
| 指示応答・parityの正式候補受入れ | native PPLゲート失敗で後続未実施。GPUの途中screenと混同しない |
| 速度・GPU packed・一般互換 | 未検証 |

旧診断は**2文書・226 scored tokensのみ**。独立devは各言語128記事で別指標。診断PPL28.649を独立devやIQ3_M全般の合格として説明しない。750更新は凍結済み規則で選ばれ、診断結果から800/1000へ差し替えていない。

| モデル・状態 | bytes | 独立dev EN PPL | 独立dev JA PPL |
| --- | ---: | ---: | ---: |
| 0.6B IQ2_M | 331,760,736 | 82.199279392269 | 102.292981823999 |
| 0.6B IQ3_M | 402,878,560 | 30.978645 | 36.984924 |
| 0.6B QAT750 | 314,213,152 | 45.187878254700 | 41.701894730854 |
| 1.7B IQ2_M | 828,885,120 | 27.515002270486 | 32.365543195710 |
| 1.7B IQ3_M | 1,029,365,888 | 19.099720 | 19.460525 |
| 1.7B Q6保護後initial・QAT前 | 803,289,568 | 31.663843428736 | 30.826188603098 |

凍結品質条件は10,000 paired article bootstrap、seed42、片側95%上限PPL比が両言語1.02以下。0.6B QAT750のIQ3_M比上限はEN/JA=1.5036681158/1.1552222192で不合格。IQ2_M比は0.5692066687/0.4210589369で改善する。

1.7B保護後initialはIQ2_M比1.1744351432/0.9718352382で日本語改善・英語悪化。IQ3_M比1.7139271356/1.6210246672で不合格。これはQAT前の結果であり、以前の未保護initialや未完のQATと混ぜて転用則を主張しない。Gemmaの別実験やタスク名の「10〜15%」を今回のQwen測定値として流用しない。

## 保持した成果物

以下の相対パスはすべて実験ルートから。

- 事前選択済み0.6B数値目標候補: `qat-protected-0.6B-seed42/hard-750.gguf`
  - SHA256: `bd24a69eedbd599b3db51b33310ea50f22918c7b56ba7c2f310d248d4dfe9dbb`
  - native dev: `dev-0.6B-seed42-step750/ppl-{en,ja}.json` と各receipt
  - 旧診断: `opened-dev-only-0.6B-seed42-step750-diagnostic.json`、`-diagnostic-replay.json`、各receipt
- 同規則の比較候補: `hard-800.gguf`、`hard-1000.gguf`。PPLは最終報告参照。
- 1.7B初期対照: `protected-rotated-1.7B-seed42/initial.gguf`、native評価 `eval-protected-initial-1.7B-v1`
- 1.7B最終checkpoint: `qat-protected-1.7B-seed42/checkpoint.json` が `checkpoint-1.pt`、step100を指す。
  - 8,623,512,813 bytes、SHA256 `64df1893c28f9b209b728ef1582444f8c24d3e4c0d2271565db526e018ccad63`
  - `final-checkpoint-integrity-1.7B-seed42.json` にpointer/hash照合記録。
  - 旧slot `checkpoint-0.pt` はstep50。mtimeや大きさで復帰点を選ばず、pointerを基準にする。`.tmp` は完成品扱いしない。
  - 最終ログstep100、hardness0.4、hard-only更新0。`dev-50.json`のみ完了、`dev-100.json`なし。訓練済みnative受入れGGUFはない。
- 監査: `qat-resume-protected-{0.6B,1.7B}-seed42/RESULT.json`、`campaign-qat-resume-{model}-seed42.json`
- 制御ログ: `campaign-restart-004.log` / `.err.log`、`train-1.7B-seed42.campaign.log`
- 失敗証拠: `.before-deterministic-v1` / `.before-tensile-v1`付きの旧監査類。削除・上書きしない。

0.6Bは1000更新・750 hard更新完了。1.7Bは100更新・soft ramp中。この異なる訓練量を揃った転用実験として扱わない。

## 実装と再現性の落とし穴

| 用途 | コード・設定 |
| --- | --- |
| 制御、stage receipt、期限、seed順 | `scripts/run_qwen3_iq3_campaign.py` |
| GPU stage入口 | `scripts/run_qwen3_iq3_ternary.py` |
| preflight・fresh再開監査 | `scripts/preflight_qwen3_qat.py`、`scripts/audit_qwen3_qat_resume.py` |
| 学習、checkpoint、runtime/provenance | `src/openternary/research/qwen_training.py` |
| native評価 | `scripts/evaluate_qwen3_ternary.py` |
| 品質条件 | `src/openternary/research/qwen_acceptance.py` |
| 凍結設定 | `configs/qwen3-iq3-ternary.yaml`、`configs/qwen3-iq3-ternary-execution.yaml` |

GPU既定のFP32 F.linearは同一入力・重みでもプロセス間で不一致だった。deterministic algorithms単独、BLAS preference単独、workspace0だけでは直らない。**torch import前**に下記を0にしてTensileを固定する。既存GPU入口は設定済み。実験外の環境やDLLは変更しない。

```text
TORCH_BLAS_PREFER_CUBLASLT=0
TORCH_BLAS_PREFER_HIPBLASLT=0
ROCBLAS_USE_HIPBLASLT=0
```

孤立GEMMの独立3プロセス×8反復、状態513・buffer199・44 trace・logits・NLLの照合後、両モデルseed42でcontinuous2対fresh1+1のcheckpoint全状態/GGUF bytes完全一致が正式PASS。これは短い再開監査で、1000更新全体の独立再訓練や他seedの保証ではない。

証拠は `runtime-repro-diagnosis.json`、`gpu-math-runtime-tensile-v1.json`、`probe-q-gemm.py` と実operand、`probe-rebuild-state-tensile-v1.py`。native private forkは `llama-source-v1` / `llama-build`。codec `OT_TQ1_G128` (type43) はこのfork専用、56 bytes/256 weights=1.75bpw。Q6保護とFP32 reference演算を含む混合モデルであり、codec単独の性能改善・通常llama.cpp互換を主張しない。

checkpointにはコード・HF source・allocation・teacher・data・IQ3_M・runtime等のprovenanceが入る。package/Qwen scriptsや入力を変更すると既存receipt/監査が失効し得る。hashエラーを回避するために古いreceiptをコピー、再署名、手編集して合格扱いしない。

## 安全に現状確認する

下記はPowerShellの読み取りのみ。学習、評価、torch import、checkpointロードは行わない。

```powershell
Set-Location 'D:\VibeCoding\OpenTernary'
$experimentRoot = 'E:\OpenTernary\runs\qwen3-iq3-ternary-001'
Get-Content -Raw -LiteralPath "$experimentRoot\FINAL_RESULT.json"
Get-Content -Raw -LiteralPath "$experimentRoot\CAMPAIGN_RESULT.json"
Get-Content -Raw -LiteralPath "$experimentRoot\qat-protected-1.7B-seed42\checkpoint.json"
Get-Content -LiteralPath "$experimentRoot\qat-protected-1.7B-seed42\training.jsonl" -Tail 1
Get-CimInstance Win32_Process -Filter "name = 'python.exe'" |
    Where-Object { $_.CommandLine -match 'qwen3-iq3-ternary-001|run_qwen3_iq3_campaign|run_qwen3_iq3_ternary' } |
    Select-Object ProcessId, ParentProcessId, CommandLine
```

終了後にstageを起動する例は載せない。旧controllerは期限切れであり、そのまま再起動しても継続実験にはならない。

## 次のエージェントの最初の仕事

1. 上記の証拠とGuilduoの最新タスクを読む。タスク名や会話の要約より実測とreceiptを優先する。
2. 追加GPU計算をせず、0.6BのIQ3_M差、1.7Bの訓練不足、FP32 reference算術差を切り分けた継続案を作る。既存IQ2/IQ3比較を使い、Q4_K_M・BF16との未取得比較や速度を取得済み扱いしない。
3. 新たな実験をするなら、目的・新規予算/期限・独立seed・比較の段階・受入れ条件をユーザーと確定する。元の24時間枠の延長として処理しない。
4. 承認後も旧ルートの成果物を保持する。新規runを用い、継続checkpointを使う場合はprovenance互換性を検証し、変更入力/コードに対応するreceiptと正式preflight・fresh再開監査を取り直す。異なる設定への継続可否を先に判断する。
5. final testは調整に使わない。凍結dev条件と成功seed条件を満たすまで開かない。Git変更操作、成果物削除、無関係な環境変更を行わない。

修正時の関連テストは `tests/test_qwen_{training,campaign,acceptance,budget,ternary,gguf,codec}.py`。終了時には再現性修正後の関連27テスト、Ruff/format、3 sourceのmypy合格を記録済み。今回の資料更新では再実行していない。実装修正が必要なら対象最小テストを選び、private forkの `gguf-py` を必要なimport pathへ追加する。runtime環境はCPU `.venv`、GPU `.venv-rocm`。

## 引き継ぎ時に貼る文面

> D:\VibeCoding\OpenTernary の docs/research/qwen3-iq3-ternary-handoff.ja.md を読み、E:\OpenTernary\runs\qwen3-iq3-ternary-001 の最終報告・結果・receiptを確認してください。旧実験は期限内に終了済み、NOT_ACCEPTED_DEVです。0.6Bの旧診断目標は単一seedで達成しましたが、独立IQ3_M品質・複数seed・訓練後1.7B転用は未達/未検証です。まず読み取りと継続案の整理だけを行い、新規学習・候補選択・final test・Git変更・成果物削除は始めないでください。GuilduoのOT-01に実測と次の判断事項があります。
