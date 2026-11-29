# OpenTernary / Gemma4 研究パッケージ

## 読む順序

`OpenTernary_Gemma4_Research_Report_20260925.ja.md`が調査報告です。
`Codex6Sol_Gemma4_Ternary_Next_Move_20260925.ja.md`がCodexへ渡す自己完結型の実行指示です。
両方をまとめて読む場合は`OpenTernary_Gemma4_Research_and_Codex_Prompt.ja.md`を開いてください。

`OPEN_TERNARY_GUIDE.ja.md`はユーザー提供の説明書の変更していないコピーです。
`math_audit.py`と`math_audit_results.json`はCPU・NumPyによる合成データ上の数学テストです。Gemma/Bonsaiの品質やGPU性能は測定していません。

## 数学テストの再実行

```sh
python math_audit.py --out math_audit_results_recheck.json
```

NumPyが必要です。モデルやデータをダウンロードせず、元リポジトリへ書き込みません。

## 状態

本パッケージの作成でユーザーのGPUジョブやautomationは再開していません。
Codexで実行する際は、ユーザー自身が実装・手動実験を明示的に依頼する必要があります。
次回の実モデル成功を保証するものではありません。最終205投影の品質合格は、指示書の保存再読込・固定ゲート・独立評価の実測で判定します。

`FILES_SHA256.json`は同梱ファイルの完全性確認用です。品質の合格証明ではありません。
