"""Write a concise outcome report from a finished v2 worker's saved evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    failure = read(root / "WORKER_FAILURE.json")
    quality = read(root / "ARTIFACT_AND_QUALITY.json")
    if failure is None and quality is None:
        raise ValueError("worker has not finished")
    dynamics = {}
    if quality:
        config = read(root / "CAMPAIGN_CONFIG.json")
        assert config is not None
        for arm in ("R1-F", "R1-U"):
            output = root / f"{arm}-LEARNING_DYNAMICS.json"
            if not output.exists():
                command = [
                    sys.executable, str(Path(__file__).with_name("audit_gemma4_response_repair_dynamics.py")),
                    "--parent-bundle", str(Path(config["initial_bundle_manifest"]).parent),
                    "--candidate-bundle", str(root / f"{arm}-bundle-512"),
                    "--initial-trainables", config["initial_trainables"],
                    "--final-trainables", str(root / arm / "trainables.safetensors"),
                    "--output", str(output),
                ]
                completed = subprocess.run(command, check=False, capture_output=True, text=True)
                if completed.returncode != 0:
                    dynamics[arm] = {"status": "AUDIT_FAILED", "diagnostic": completed.stderr[-1000:]}
                    continue
            item = read(output)
            dynamics[arm] = {k: v for k, v in item.items() if k != "per_target"} if item else None
    progress = {arm: read(root / arm / "progress.json") for arm in ("R1-F", "R1-U")}
    held = {arm: read(root / f"{arm}-HELD-512.json") for arm in progress}
    parent = read(root / "HELD_PARENT_CORRECTED.json")
    replay = read(root / "RUNTIME_REPLAY_REPORT.json")
    summary = {
        "status": "COMPLETE" if quality else "STOPPED",
        "generated_utc": datetime.now(UTC).isoformat(),
        "arms": {
            arm: {
                "updates": len(item["updates"]) if item else 0,
                "student_nonpad_tokens": item["processed_nonpad_tokens"] if item else 0,
                "response_loss_positions": item["response_loss_active_tokens"] if item else 0,
                "held_human_raw_exact": held[arm]["student_human_raw_exact"] if held[arm] else None,
                "held_teacher_token_agreement": held[arm]["teacher_token_agreement"] if held[arm] else None,
            } for arm, item in progress.items()
        },
        "parent_held_human_raw_exact": parent["student_human_raw_exact"] if parent else None,
        "replay": replay["status"] if replay else None,
        "selected_arm": quality["selected_arm"] if quality else None,
        "quality": quality["status"] if quality else "NOT_MEASURED",
        "quality_summary": quality["quality_summary"] if quality else None,
        "quality_gate": quality["quality_gate"] if quality else None,
        "failure": {k: failure[k] for k in ("error_type", "error") if k in failure} if failure else None,
        "learning_dynamics": dynamics,
        "artifact": "NEW_CANDIDATE_EXPORTED" if quality else "PARTIAL_OR_NOT_EXPORTED",
        "final_test": "SEALED",
        "final_test_access_count": 0,
    }
    path = root / "FINAL_RESULT.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    arm_lines = [
        f"| {arm} | {item['updates']} | {item['student_nonpad_tokens']} | "
        f"{item['response_loss_positions']} | {item['held_human_raw_exact']} |"
        for arm, item in summary["arms"].items()
    ]
    text = "\n".join([
        "# Gemma 4 response repair v2 最終実行記録",
        "",
        f"更新：{summary['generated_utc']}。承認済み新phase上限20時間、品質未通過停止線16時間。",
        "",
        f"- IMPLEMENTATION: {'PASS' if quality else 'PARTIAL'}",
        f"- RUNTIME: {summary['replay'] or 'NOT_MEASURED'}",
        f"- EXPERIMENT_ENDPOINT: {'COMPLETE' if quality else 'RUNTIME_OR_BUDGET_BLOCKED'}",
        f"- ARTIFACT: {summary['artifact']}",
        f"- QUALITY: {summary['quality']}",
        "- FINAL_TEST: SEALED (access_count 0)",
        "",
        "| 枝 | 更新 | student non-pad | 回答loss位置 | held人手厳密一致 /128 |",
        "|---|---:|---:|---:|---:|",
        *arm_lines,
        "",
        f"親候補held人手厳密一致：{summary['parent_held_human_raw_exact']}/128。",
        f"選択枝：{summary['selected_arm'] or '未選択'}。",
        f"品質summary：{json.dumps(summary['quality_summary'], ensure_ascii=False) if quality else '未測定'}。",
        f"停止理由：{summary['failure']['error'] if failure else 'なし'}。",
        f"学習変数・hard符号の変化：{json.dumps(dynamics, ensure_ascii=False) if quality else '未測定'}。",
        "",
        "heldは選択用データ。正式品質は保存済み全205のfresh new-devでのみ判定。",
        "独立した複数学習seedと封印final_testは未実施。",
        "詳細は `FINAL_RESULT.json`、`PAIRED_ARM_RESULTS.json`、`ARTIFACT_AND_QUALITY.json`、",
        "各枝のcheckpoint・held・export報告、`RESOURCE_LEDGER.json`を参照。",
        "",
    ])
    (root / "FINAL_REPORT.ja.md").write_text(text, encoding="utf-8")
    print(json.dumps({"status": summary["status"], "quality": summary["quality"], "report": str(root / "FINAL_REPORT.ja.md")}))


if __name__ == "__main__":
    main()
