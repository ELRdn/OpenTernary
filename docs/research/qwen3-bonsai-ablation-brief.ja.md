# Codex設計書：Qwen3 0.6B Bonsai要素アブレーション（GPU）

作成: 2026-10-26 DSH（Scarlet）。状態: **承認済み（2026-10-26 ユーザー承認: 72 GPU時間・2026-11-05〜11-18）**。
目的: Qwen3 0.6Bでternary手法を確立し、Gemma 4 E2Bへ持ち込めるレシピとノウハウを得る。本書の判定ルールは事前登録であり、実行開始時に本書のSHA256を新runの `PREREGISTRATION.json` に記録し、以後変更しない。

## 提案予算・期限

| 項目 | 提案値 | 根拠 |
| --- | --- | --- |
| 期間 | 2026-11-05〜11-18（OT-01完了後） | OT-01の比較相手Cを最終比較に使うため |
| GPU上限 | **72 GPU時間**（RX 9070 XT、1枚） | 既存0.6B QATは1,000更新で17,333秒（約4.8h）。下表合計約60h＋余裕20% |
| 人手 | 1日30分以内の確認 | 14日計画のOpenTernary 15%配分を守る |
| 打ち切り | GPU 72h到達、または11-18 23:59 JSTのいずれか早い方 | 延長しない。未完了の段は未実施として報告 |

| 段 | 内容 | 推定GPU |
| --- | --- | ---: |
| S0 | 新コードでA0を50更新だけ再生し、旧 `dev-50.json` のlossと一致を確認 | 0.3h |
| S1 | 単一要素arm A1/A2/A3/A4（seed42、各1,000更新） | 19h |
| S2 | 採用要素の組合せ A5（seed42/43/44） | 14.5h |
| S3 | A5の学習量4倍（4,000更新、seed42） | 19h |
| S4 | 最終候補のnative export＋独立dev評価 | 2h |

## 背景（根拠）

- 実施済み: 固定signed Hadamard H128 → GPTQ初期化 → QAT 1,000更新（soft 250 → hard 750）、STEは閾値0.5sの自由kゼロ化、BF16 teacherでKD（top-64、T=2）、projectionの約50%のみternary・残りQ6。結果: IQ2_Mには優位、IQ3_Mには不合格（`docs/research/qwen3-iq3-ternary-handoff.ja.md`）。
- Bonsai 2の観測（https://github.com/ELRdn/bonsai-ternary-REA の docs/03b, 04。27Bの2テンソルが中心、2Bは参考値）:
  回転ブロックは2B/4Bで512・27Bで1,024 / 128個中ちょうど42個をゼロにする固定k / 非ゼロの符号を99.97%保存 / scaleはLS最適の約1.03倍（absmaxの約0.4倍）/ マスクは重みMSE最小ではなく、出力に効く重みを残すと推測される。
- 推測（未検証）: 品質差の主因は学習量。Bonsaiの学習量は非公開。

## Arms（すべて新run `E:\OpenTernary\runs\qwen3-bonsai-ablation-001`）

共通設定: `configs/qwen3-iq3-ternary.yaml` のデータ・teacher・lr・seq・soft/hardスケジュールを固定。変えるのは下表の1要素のみ。

| arm | 変更点 | 実装メモ |
| --- | --- | --- |
| A0 | 現行レシピ（対照） | 旧 `qat-protected-0.6B-seed42` のdev値を再利用。S0の一致確認に合格した場合のみ。不一致なら再学習（+4.8h、予算内で吸収） |
| A1 | 回転ブロック H128 → **H512** | `signed_hadamard_last_dim` は可変ブロック対応済み。hidden 1024・intermediate 3072はどちらも512で割り切れる。nativeはH128固定（`ot_signed_h128`）のため、native対応はS4の勝者がA1を含む場合のみ行う |
| A2 | **固定k 42/128 ＋ 符号保存**（大きさtop-86） | hard forward: 各G128グループで\|latent/s\|の上位86個を `sign(latent)`、残り0。backwardは既存のclipped STE。既存 `symmetric_hard_ste` は変更せず、新関数を追加する |
| A3 | 固定k 42/128 ＋ 符号保存（**出力感知**） | 重要度 = w²·diag(Gram)（train-only BF16 Gram、既存GPTQ入力）で上位86個。dev/testデータはGramに使わない |
| A4 | **ternary対象を全projection（100%）に拡大** | Q6保護は外す。埋め込み/headは現行のまま。ファイルbytesは変わるので記録する |
| A5 | A1〜A4のうち採用されたものの組合せ | 採用0件ならA5は実施せず、S3はA0を4倍にする |
| A5×4 | A5の学習量4倍（soft 250固定、hard 3,750） | — |

全armで記録する診断値: ゼロ率、グループ内ゼロ数の分布、非ゼロの符号一致率（BF16の回転後重みと比較）、s/absmax、s/LS最適。Bonsaiの観測値と並べる（品質判定には使わない）。

## 判定ルール（事前登録・変更禁止）

**S1の採否**（GPU hard dev、既存 `hard_dev`、同じ128記事×2言語、step 750と1,000の両方で評価）:
- 採用: step 1,000で、EN・JAとも対照A0に対するPPL比 ≤ 0.99、かつstep 750でもどちらの言語も ≥ 1.00 にならない。
- 不採用: 上記以外。A3はA2より良い場合のみ採用し、A2とA3は同時に採用しない。
- 診断値やtrain lossは採否に使わない。

**最終判定**（S4、native評価、`qwen_acceptance.py` の既存paired bootstrapをそのまま使用）:
- 比較相手は、OT-01で決まるC（候補以下のbytesで最良のPTQ）とIQ3_M。
- 「C優位」: EN・JAとも片側95%上限 < 1.00（比 = 候補/C）。
- 「IQ3_M同等」: 既存の凍結条件（上限 ≤ 1.02）。
- 再現性: A5は3 seed中2 seed以上で、seed42と同じ採否方向であること。満たさない場合は「seed依存」と報告する。
- final testは開封しない。開封にはユーザーの明示許可が必要。

## Do not change

- 旧run（`qwen3-iq3-ternary-001`、`qwen3-ot01-pareto-001`）の成果物
- 凍結データ、teacher、評価IDs、`qwen_acceptance.py` の判定ロジック、既存の `symmetric_hard_ste`
- Git操作、環境/DLL。GPU入口のTensile固定（`TORCH_BLAS_PREFER_*=0`、`ROCBLAS_USE_HIPBLASLT=0`）は必ず維持する
- 予算・期限の延長、判定ルールの事後変更

## Acceptance criteria

- S0の一致確認が記録されている（不一致時はA0を再学習）。
- 各armで dev PPL（step 750/1,000）・診断値・GPU時間・ファイルbytesが `RESULT.json` に入力hash付きで揃う。
- 採否を機械的に適用した結果と、A5の構成が明記されている。
- S4の最終判定（C優位 / IQ3_M同等 / いずれでもない）、seed再現性、未実施段の一覧。
- `REPORT.ja.md` に、根拠と推測の区別、Gemma 4 E2Bへの移植メモ（ブロック幅、Gemmaの1536次元入力の分割、Q6保護の要否）が書かれている。

## Tests to run

- 新しいhard関数（固定k・符号保存）の単体テスト: 各グループのゼロがちょうど42個、非ゼロの符号がlatentと一致、同順位の扱いが決定的。
- H512で、量子化無効時に全モデルNLLの差が1e-5以下（回転の恒等性）。
- 既存の `tests/test_qwen_{training,ternary,acceptance,codec}.py`、Ruff/format、mypy（変更ファイル）。

## Expected output（Codex返却）

```text
Summary:
Files changed:
Tests:
Risks:
Open questions:
```

段の区切りごとに、Guilduoの該当Questへ実測と次アクションを記録する。
