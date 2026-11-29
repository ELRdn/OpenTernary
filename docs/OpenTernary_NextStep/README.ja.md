# OpenTernary 次の検証パッケージ（2026-09-26）

最初に読むもの：`Research_Report.ja.md`。
Codexへ引き継ぐもの：`Codex_Next_Experiment.ja.md`。
両方をまとめて渡すもの：`Research_and_Codex_Prompt.ja.md`。

今回の主提案は、旧Cayley campaignを停止・保全したまま、別recipeとして、回転なしの学習可能G128三値化を検証することです。CAT-Q-inspiredであり、未公開の公式trainerの完全再現ではありません。

## 含まれるもの

- 研究レポート、一次資料の参照先、未確認事項。
- Codex向けの段階的実装・実験計画。
- ユーザー提供の最新版説明書のコピーと、直前版からの差分。
- 合成CPUデータで実行した数式・保存契約テストとJSON結果。
- ファイルのSHA-256一覧。

## 含まれないもの

Gemmaの重み、ユーザーの未追跡trainer、実機ROCm診断の原JSON、学習checkpoint、第三者の論文PDF、Gemmaで合格した新モデルは含まれません。

数学テスト：

```sh
python verify_mathematical_contracts.py --output mathematical_results_rerun.json
```

Python 3.10以上、numpy、torchが必要です。ネットワークやモデル取得は行いません。実行済み環境はPython3.13.5 / torch2.10.0+cpuであり、ユーザーのROCm環境とは異なります。

テストのpassは数式・合成データの検査に限定されます。Gemmaの205品質ゲートやGPU再開同一性のpassではありません。

実装・研究ジョブの開始にはユーザーの明示依頼が必要です。既存automation、旧pilot、final_testの封印は解除しません。
