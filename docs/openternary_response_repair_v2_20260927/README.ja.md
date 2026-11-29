# OpenTernary response repair v2

最新の結果はrepairの品質不合格ではなく、各8更新のsmoke後に時間・露出設計で停止したもの。目的は既存全205 hard ternaryからの応答回復実験を、評価まで完走できる形へ直すこと。

- `Research_and_Codex_Prompt.ja.md`：統合版。
- `Research_Report.ja.md`：今回の分析・一次資料・予算の計算・未確認事項。
- `Codex6Sol_Repair_v2.ja.md`：Codexへの改訂計画。10時間新phase/token改訂は未承認。旧停止・final_test・automationは維持。
- `verification/audit_plan.py`、`results.json`、`run.log`：CPU数学9検査と予算計算。Gemma/ROCmの実験ではない。
- `inputs/`：今回の元添付3本。
- `SHA256.json`：このmanifest自身を除いた配布物のhash。

検査を再実行：`python verification/audit_plan.py`（torchが必要）。このスクリプトはGPU学習も外部通信も資源上限変更も行わない。

成功を保証する資料ではない。固定G128・正準205投影・同じsource・全品質ゲートを維持する。
