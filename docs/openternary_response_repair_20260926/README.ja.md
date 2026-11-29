# OpenTernary Response Repair 研究パッケージ

基準日：2026-09-26。

## 入口

- `Research_and_Codex_Prompt.ja.md`：分析＋Codexへの実行指示をまとめた統合版。
- `Research_Report.ja.md`：分析のみ。
- `Codex6Sol_Response_Repair_Prompt.ja.md`：実行指示のみ。
- `verify_math.py`：合成データのCPU数学検査。
- `evidence/math_results.json`：9検査の実行結果。
- `evidence/decision_metrics.json`：固定devゲートの再計算。
- `inputs/`：今回のユーザー提供3資料。
- `SHA256SUMS.txt`：本manifest自身を除くファイルhash。

## 数学検査の再実行

既存のnumpy・torchが入ったPythonで、次を実行する。モデルやネットワーク接続は不要。

```bash
python verify_math.py --output evidence/math_results_recheck.json
```

この検査はGemmaの推論、学習、Windows ROCm、PPL・指示品質の再現ではない。

## 現在の研究判断

全205の実行再現性と固定devのPPLは回復したという添付報告がある。一方、指示3/64・collapse1/64で品質不合格。次はbase1024を保全し、教師回答文脈と量子化内A/Bの解凍を2×2で検証する。新final_test、旧Cayley枝、automationの停止を維持する。
