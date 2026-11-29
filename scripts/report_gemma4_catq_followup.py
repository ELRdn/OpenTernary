"""Summarize executed evidence without treating an unfinished job as acceptance."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from openternary.research.catq_joint_runner import atomic_json
from openternary.research.global_ternary.contracts import sha256_file

LABELS = ("data_control_42", "data_generated_42", "joint_seed_43", "joint_seed_44")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def evidence(path: Path) -> dict[str, Any]:
    value = read(path)
    return {"path": str(path), "sha256": sha256_file(path), "status": value.get("status")} if value else {}


def offload_gate_path(root: Path) -> Path:
    audit = read(root / "OUTSIDE_KV_METADATA_AUDIT.json")
    return Path(audit["gate_report"]) if audit else root / "SAVED_ACTIVATION_OFFLOAD_GATE.json"


def contract_reports(root: Path, spec: dict[str, Any], repeats: list[dict[str, Any]]) -> dict[str, Any]:
    """Link actual validation records; do not manufacture missing acceptance evidence."""
    parent = Path(spec["parent_run"])
    runtime_evidence = {
        "production_math": root / "MATH_VALIDATION.json",
        "no_quant_identity": parent / "noquant_205_identity.json",
        "independent_soft_hard_update": parent / "RUNTIME_CONTRACT_REPORT.json",
        "checkpointed_fullkl_replay": parent / "CHECKPOINTED_RUNTIME_REPORT.json",
        "followup_shuffled_replay": root / "FOLLOWUP_RUNTIME_REPORT.json",
    }
    if (root / "OUTSIDE_KV_OFFLOAD_AMENDMENT.json").exists():
        runtime_evidence["saved_activation_offload_replay"] = offload_gate_path(root)
    runtime_ok = all(str(read(path).get("status", "")).startswith("PASS") for path in runtime_evidence.values())
    runtime = {
        "status": "PASS_EXECUTED_RUNTIME_CONTRACTS" if runtime_ok else "RUNTIME_EVIDENCE_INCOMPLETE_OR_FAILED",
        "evidence": {name: evidence(path) for name, path in runtime_evidence.items()},
        "scope": "no-rotation recipes recorded by the linked reports; no untested configuration is accepted",
        "old_cayley_status": spec["old_cayley_status"],
        "untested": ["power-loss fault injection", "full-pipeline independent initialization seeds43/44"],
    }
    atomic_json(root / "RUNTIME_CONTRACT_REPORT.json", runtime)
    # The legacy dev report omits source/parameter hashes. A fresh BF16 report
    # supplies those independently; v4 is a source-only reference until then.
    baseline_path = root / "bf16_dev_fresh.json"
    if not baseline_path.exists():
        baseline_path = root / "bf16_v4.json"
    baseline = read(baseline_path)
    frozen_files = read(root / "FROZEN_IMPLEMENTATION.json")["files"]
    evaluator_key = "src\\openternary\\research\\catq_followup_eval.py"
    evaluator_hash = frozen_files[evaluator_key]
    canonical = read(Path(spec["canonical_manifest"]))["rotations"]
    candidates = []
    for label in LABELS:
        evaluation = read(root / f"{label}_dev.json")
        bundle_path = root / label / "hard_bundle" / "manifest.json"
        bundle = read(bundle_path)
        if not evaluation or not bundle:
            continue
        entries = bundle["entries"]
        checks = {
            "canonical205": bundle["target_count"] == 205 and set(entries) == set(canonical),
            "manifest_unchanged_since_evaluation": sha256_file(bundle_path) == evaluation["bundle_manifest_sha256"],
            "source_matches_registered_and_bf16": bundle["source_identity"]
            == evaluation["source_identity"]
            == baseline["source_identity"]
            == spec["source_identity"],
            "untargeted_matches_bf16": evaluation["untargeted_parameters"] == baseline["untargeted_parameters"],
            "group128_positive_fp32_scale_contract": bundle["group_size"] == 128 and bundle["scale_dtype"] == "float32",
            "symmetric_identity_contract": bundle["code_alphabet"] == [-1, 0, 1] and bundle["rotation"] == "identity",
            "all_64_token_traces": len(evaluation["instruction_token_trace"]) == 64,
            "model_dtype_device_match_bf16": evaluation["quality"]["model"] == baseline["quality"]["model"],
            "protocol_matches_bf16": evaluation["quality"]["protocol"] == baseline["quality"]["protocol"],
            "environment_matches_bf16": evaluation["quality"]["measurement_environment"]
            == baseline["quality"]["measurement_environment"],
            "frozen_evaluator_matches_bf16": evaluation["evaluator_sha256"]
            == baseline["evaluator_sha256"]
            == evaluator_hash,
        }
        candidates.append(
            {
                "label": label,
                "status": "PASS_EVALUATED_BUNDLE_CONTRACT" if all(checks.values()) else "FAIL_ARTIFACT_CONTRACT",
                "checks": checks,
                "target_count": len(entries),
                "group_count": sum(entry["group_count"] for entry in entries.values()),
                "manifest": evidence(bundle_path),
                "fresh_evaluation": evidence(root / f"{label}_dev.json"),
                "fresh_repeat": evidence(root / f"{label}_dev_repeat.json"),
                "payload_validation": "each successful fresh evaluation calls verify_bundle: file hashes, keys={codes,scales}, int8 alphabet, shape/group count, finite positive FP32 scales",
                "quality_status": evaluation["status"],
            }
        )
    artifact_ok = (
        len(candidates) == len(repeats) == len(LABELS)
        and all(row["status"].startswith("PASS") for row in candidates)
        and all(row["exact_equal"] for row in repeats)
    )
    artifact = {
        "status": "PASS_205_ARTIFACT_AND_FRESH_RELOAD" if artifact_ok else "INCOMPLETE_OR_FAILED",
        "candidates": candidates,
        "bf16_parameter_reference": evidence(baseline_path),
        "targetless_evidence": evidence(root / "targetless_probe.json"),
        "targetless_scope": "original1024 pilot: forbidden original205 tensor reads=0, training state reads=0, exact logits and untargeted hash; new candidates use the same codes/scales contract and ordinary loader",
        "native_packed_inference": False,
        "attention_evidence": {
            "implementation": "eager",
            "scope": "set explicitly by the hash-pinned evaluator before evaluation; not a field in quality-runner-v1 protocol fingerprint",
            "frozen_evaluator_sha256": evaluator_hash,
        },
        "any_dev_gate_passed": bool(candidates)
        and any(row["quality_status"] == "PASS_OPENED_SPLIT_ONLY" for row in candidates),
    }
    atomic_json(root / "ARTIFACT_REPORT.json", artifact)
    return {"runtime": runtime["status"], "artifact": artifact["status"]}


def report(root: Path) -> None:
    spec = read(root / "RUN_MANIFEST.json")
    parent = Path(spec["parent_run"])
    evaluations = []
    repeats = []
    incomplete = []
    progress = {}
    old_bf16 = read(parent / "bf16_new_dev_fresh.json")
    new_bf16 = read(root / "bf16_dev_fresh.json")
    if not new_bf16:
        incomplete.append("bf16_dev_fresh")
    else:
        bf16_checks = {
            "summary": old_bf16["quality"]["summary"] == new_bf16["quality"]["summary"],
            "perplexity_aggregation": old_bf16["quality"]["perplexity"] == new_bf16["quality"]["perplexity"],
            "protocol": old_bf16["quality"]["protocol_fingerprint"] == new_bf16["quality"]["protocol_fingerprint"],
            "data": old_bf16["data_sha256"] == new_bf16["data_sha256"],
            "answer_response_hashes": [x["response_sha256"] for x in old_bf16["quality"]["instructions"]["results"]]
            == [x["response_sha256"] for x in new_bf16["quality"]["instructions"]["results"]],
        }
        atomic_json(
            root / "BF16_DEV_REPLAY_REPORT.json",
            {
                "status": "PASS_EXACT_BF16_REPLAY" if all(bf16_checks.values()) else "REPLAY_DIFFERENCE",
                "checks": bf16_checks,
                "legacy": evidence(parent / "bf16_new_dev_fresh.json"),
                "fresh": evidence(root / "bf16_dev_fresh.json"),
                "scope": "legacy report lacks explicit token trace; new report records all64 sequences and source/untargeted hashes",
            },
        )
    for label in LABELS:
        progress[label] = read(root / label / "progress.json")
        candidate = read(root / f"{label}_dev.json")
        second = read(root / f"{label}_dev_repeat.json")
        if not candidate:
            incomplete.append(label + "/training_or_first_dev")
        elif not second:
            incomplete.append(label + "/fresh_repeat")
        if candidate:
            evaluations.append(
                {
                    "label": label,
                    "summary": candidate["quality"]["summary"],
                    "status": candidate["status"],
                    "gate": candidate["quality_gate"],
                    "bundle_manifest_sha256": candidate["bundle_manifest_sha256"],
                }
            )
        if candidate and second:
            same = {
                "summary": candidate["quality"]["summary"] == second["quality"]["summary"],
                "perplexity_aggregation": candidate["quality"]["perplexity"] == second["quality"]["perplexity"],
                "answer_tokens": candidate["instruction_token_trace"] == second["instruction_token_trace"],
                "untargeted": candidate["untargeted_parameters"] == second["untargeted_parameters"],
                "bundle": candidate["bundle_manifest_sha256"] == second["bundle_manifest_sha256"],
                "source": candidate["source_identity"] == second["source_identity"],
                "protocol": candidate["quality"]["protocol_fingerprint"] == second["quality"]["protocol_fingerprint"],
                "data": candidate["data_sha256"] == second["data_sha256"],
                "model_dtype_device": candidate["quality"]["model"] == second["quality"]["model"],
                "environment": candidate["quality"]["measurement_environment"]
                == second["quality"]["measurement_environment"],
                "evaluator_implementation": candidate["evaluator_sha256"] == second["evaluator_sha256"],
            }
            repeats.append({"label": label, "checks": same, "exact_equal": all(same.values())})
    contracts = contract_reports(root, spec, repeats)
    canaries = []
    offload_amendment = read(root / "OUTSIDE_KV_OFFLOAD_AMENDMENT.json")
    for prefix in ("shared_offload", "outside_kv"):
        for arm in ("A_absmean_rank8", "B_catq_rank8", "C_catq_rank64"):
            path = root / f"{prefix}_{arm}" / "report.json"
            if prefix == "outside_kv" and arm in offload_amendment.get("replacement_reports", {}):
                path = Path(offload_amendment["replacement_reports"][arm])
            result = read(path)
            if result:
                canaries.append(
                    {
                        "evidence": str(path.relative_to(root)),
                        "status": result["status"],
                        "elapsed_seconds": result["elapsed_seconds"],
                        "prefix_vs_full_exact_equal": result["prefix_vs_full_exact_equal"],
                        "activation_storage": read(path.parent / "activation_storage.json").get("mode", "GPU"),
                        **{
                            k: result[k]
                            for k in (
                                "arm",
                                "window_layers",
                                "processed_nonpad_tokens",
                                "hard_only_nonpad_tokens",
                                "initial_held_output_relative_mse",
                                "final_held_output_relative_mse",
                                "train_held_gap",
                                "hard_code_changed_fraction",
                                "hard_zero_fraction",
                                "initial_hard_full_model_probe",
                                "final_hard_full_model_probe",
                            )
                        },
                        "peak_allocated_bytes": max(x["peak_vram_bytes"] for x in result["updates"]),
                        "shared_kv_observations": len(result["shared_kv_observations"]),
                    }
                )
            elif prefix == "outside_kv":
                incomplete.append(f"{prefix}_{arm}")
    main_tokens = sum(v.get("processed_nonpad_tokens", 0) for v in progress.values())
    canary_tokens = sum(v["processed_nonpad_tokens"] for v in canaries)
    replay_tokens = sum(
        read(root / f"order_replay_{part}" / "progress.json").get("processed_nonpad_tokens", 0)
        for part in ("continuous", "split")
    )
    offload_reference = read(root / "cpu_saved_reference_B/report.json")
    replay_tokens += offload_reference.get("processed_nonpad_tokens", 0)
    old_ledger = read(parent / "RESOURCE_LEDGER.json")
    old_tokens = old_ledger["recorded_optimization_nonpad_tokens_including_diagnostics"]
    byte_counts = {str(base): sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) for base in (parent, root)}
    now = datetime.datetime.now(datetime.UTC)
    created = datetime.datetime.fromisoformat(read(parent / "RUN_MANIFEST.json")["created_utc"])
    resources = {
        "status": "IN_PROGRESS" if incomplete else "MEASURED",
        "created_utc": now.isoformat(),
        "followup_main_nonpad_tokens": main_tokens,
        "followup_canary_nonpad_tokens": canary_tokens,
        "followup_replay_nonpad_tokens": replay_tokens,
        "saved_activation_offload_replay_nonpad_tokens": offload_reference.get("processed_nonpad_tokens", 0),
        "followup_total_nonpad_tokens": main_tokens + canary_tokens + replay_tokens,
        "cumulative_recorded_nonpad_tokens": old_tokens + main_tokens + canary_tokens + replay_tokens,
        "prior_recorded_nonpad_tokens": old_tokens,
        "active_bytes_by_run": byte_counts,
        "cumulative_active_bytes": sum(byte_counts.values()),
        "limits": spec["limits"],
        "conservative_parent_wall_elapsed_seconds": (now - created).total_seconds(),
        "new_teacher_generated_tokens": read(root / "completion_cache_balanced/report.json").get(
            "teacher_generated_tokens"
        ),
        "component_wall_seconds": {
            part: sum(row.get(part, 0) for v in progress.values() for row in v.get("updates", []))
            for part in (
                "teacher_forward_seconds",
                "student_forward_loss_seconds",
                "backward_including_checkpoint_recompute_seconds",
            )
        },
        "hard_only_nonpad_tokens_by_candidate": {
            label: value.get("hard_only_nonpad_tokens") for label, value in progress.items()
        },
        "optimizer_updates_by_candidate": {label: len(value.get("updates", [])) for label, value in progress.items()},
        "unique_sequences_by_candidate": {
            label: len({row["shard_sha256"] for row in value.get("updates", [])}) for label, value in progress.items()
        },
        "unique_input_nonpad_tokens_by_candidate": {
            label: sum({row["shard_sha256"]: row["nonpad_tokens"] for row in value.get("updates", [])}.values())
            for label, value in progress.items()
        },
        "unique_row_ids_by_candidate": {
            label: len({row["row_id"] for row in value.get("updates", [])}) for label, value in progress.items()
        },
        "unique_token_definition": "input tokens counted once per distinct executed cache shard within each branch. UNIQUE_INPUT_AUDIT.json independently verifies all registered shards have distinct non-pad token arrays. Row_id alone is not a sequence identity; overlapping substrings across distinct sequences are not deduplicated.",
        "registered_unique_input_audit": read(root / "UNIQUE_INPUT_AUDIT.json"),
        "training_wall_seconds_by_candidate": {
            label: value.get("elapsed_seconds") for label, value in progress.items()
        },
        "canary_wall_seconds": sum(row["elapsed_seconds"] for row in canaries),
        "peak_resources_by_candidate": {
            label: {
                key: max((row.get(key, 0) for row in value.get("updates", [])), default=0)
                for key in ("peak_vram_bytes", "peak_reserved_bytes", "process_rss_bytes")
            }
            for label, value in progress.items()
        },
        "resource_measurement_scope": "GPU allocator peaks are reset per optimizer update; process RSS is the maximum of update-time samples, not continuous peak RSS. Startup, export and evaluation are separate phases.",
        "note": "wall timings include dispatch/transfers; backward includes activation recomputation, not isolated kernel time",
    }
    jobs = [
        row
        for path in sorted(root.glob("phase*_jobs.status.json"))
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]
    resources["sequential_job_wall_seconds_including_failed_attempts"] = sum(
        (
            datetime.datetime.fromisoformat(row["finished"]) - datetime.datetime.fromisoformat(row["started"])
        ).total_seconds()
        for row in jobs
        if "finished" in row
    )
    resources["job_time_scope"] = (
        "wall time of each sequential worker, including loading, export, evaluation, CPU audits and failed attempts; not isolated GPU kernel time"
    )
    resources["budget_checks"] = {
        "followup_tokens": resources["followup_total_nonpad_tokens"] <= spec["limits"]["followup_nonpad_tokens"],
        "cumulative_tokens": resources["cumulative_recorded_nonpad_tokens"] <= spec["limits"]["total_nonpad_tokens"],
        "cumulative_disk_stop": resources["cumulative_active_bytes"] <= spec["limits"]["stop_active_bytes"],
        "additional_disk_limit": byte_counts[str(root)] <= spec["limits"]["max_additional_artifact_bytes"],
        "finished_jobs_before_deadline": all(
            datetime.datetime.fromisoformat(row["finished"])
            <= datetime.datetime.fromisoformat(spec["limits"]["hard_deadline_utc"])
            for row in jobs
            if "finished" in row
        ),
    }
    atomic_json(root / "RESOURCE_LEDGER_FOLLOWUP.json", resources)
    atomic_json(
        root / "ABLATION_REPORT.json",
        {
            "canaries": canaries,
            "data_and_seed_dev": evaluations,
            "matched_data_budget": read(root / "DATA_ABLATION_BUDGET.json"),
            "seed_scope": spec["experiments"]["joint_seed_replicas"]["scope"],
            "order_control": "parent seed42 pilot uses cache order; new seeds43/44 shuffle exactly the same first1024 rows. This is one fixed-order control and two order permutations, not three independently initialized pipelines.",
            "rank_conclusion": "8-update canary does not establish rank64 superiority or convergence",
            "activation_storage_amendment": offload_amendment,
            "activation_storage_equivalence": evidence(offload_gate_path(root)),
            "legacy_kv_schema_audit": read(root / "OUTSIDE_KV_METADATA_AUDIT.json"),
        },
    )
    atomic_json(
        root / "FRESH_RELOAD_REPORT.json",
        {
            "status": "IN_PROGRESS"
            if len(repeats) < 4
            else "PASS_EXACT_FRESH_RELOAD"
            if all(row["exact_equal"] for row in repeats)
            else "REPLAY_DIFFERENCE",
            "candidates": repeats,
            "targetless_original_pilot": read(root / "targetless_probe.json"),
        },
    )
    finished_labels = {row["label"] for row in repeats if row["exact_equal"]}
    stages = {
        "A": {
            "status": "VERIFIED_WITH_RECORDED_SCOPE",
            "note": "fixed-source/data/resource audits; actual optimizer state and two train-document FP64 NLL references",
            "evidence": [
                "OPTIMIZER_STATE_AUDIT.json",
                "DATA_ABLATION_BUDGET.json",
                str(parent / "BF16_NLL_REFERENCE.json"),
            ],
        },
        "B": {
            "status": "IMPLEMENTED_AND_CPU_VERIFIED",
            "note": "production soft gradcheck, boundaries, rank0 fixed centre, finite-domain guards; 26 cases",
            "evidence": ["MATH_VALIDATION.json"],
        },
        "C": {
            "status": contracts["runtime"],
            "note": "new checkpointed factor runner: exact continuous10 vs fresh-process5+5; old Cayley remains blocked",
            "evidence": ["RUNTIME_CONTRACT_REPORT.json", "FOLLOWUP_RUNTIME_REPORT.json"],
        },
        "D": {
            "status": "SIX_SHARED_CANARIES_EXECUTED" if len(canaries) == 6 else "SHARED_CANARIES_IN_PROGRESS",
            "note": "A/B/C each8 updates, windows12-15 and16-19; rank convergence and 60 epochs not verified",
            "evidence": [row["evidence"] for row in canaries],
        },
        "E": {
            "status": "PRIOR_18_WINDOWS_205_TARGETS_COMPLETE_QUALITY_FAILED",
            "note": "genuine Gemma forward with student K/V; prior window reconstruction covers all35 layers",
            "evidence": [str(parent / "window_B_smoke/progress.json"), str(parent / "window_B_new_dev_fresh.json")],
        },
        "F_data": {
            "status": "MATCHED_INPUT_TOKEN_COMPARISON_EXECUTED"
            if {"data_control_42", "data_generated_42"} <= finished_labels
            else "IN_PROGRESS",
            "note": "32 train parents; 24576 input tokens per arm; unequal scored-token/update budgets are disclosed",
            "evidence": ["DATA_ABLATION_BUDGET.json", "ABLATION_REPORT.json", "FRESH_RELOAD_REPORT.json"],
        },
        "F_logit": {
            "status": "PRIOR_TOP64_AND_FULLKL_AUDITED",
            "note": "full-vocabulary T2 KL +0.1CE is a separately recorded loss version",
            "evidence": [str(parent / "TAIL_MASS_AUDIT.json"), str(parent / "FULL_KL_PROBE.json")],
        },
        "F_joint": {
            "status": "ORDER_SEEDS43_44_EXECUTED"
            if {"joint_seed_43", "joint_seed_44"} <= finished_labels
            else "IN_PROGRESS",
            "note": "same completed seed42 window initialization; 1024 hard updates each; centre/scale/threshold trained and A/B frozen",
            "evidence": ["ABLATION_REPORT.json", "FRESH_RELOAD_REPORT.json"],
        },
        "artifact": {
            "status": contracts["artifact"],
            "note": "int8 codes +FP32 G128 scales; targetless loader independently verified on the original pilot",
            "evidence": ["ARTIFACT_REPORT.json", "targetless_probe.json"],
        },
        "quality": {
            "status": "EVALUATIONS_IN_PROGRESS" if len(evaluations) != 4 else "MEASURED_FIXED_GATE",
            "candidate_statuses": {row["label"]: row["status"] for row in evaluations},
            "note": "all conditions required, no rounding of the 2-point instruction threshold",
            "evidence": ["ABLATION_REPORT.json", "REGRESSION_REPORT.json"],
        },
        "final_acceptance": {
            "status": "NOT_ACHIEVED",
            "note": "sealed final_test; full-pipeline independent initialization seeds and native packed performance unverified",
            "evidence": [
                "FINAL_PRESERVATION_AUDIT.json"
                if (root / "FINAL_PRESERVATION_AUDIT.json").exists()
                else "PRESERVATION_AUDIT.json"
            ],
        },
    }
    atomic_json(root / "COMPLETION_MATRIX.json", stages)
    matrix = [
        "# 指示書の達成状況",
        "",
        f"更新: {now.astimezone().isoformat(timespec='seconds')}",
        "",
        "|項目|状態|検証範囲|",
        "|---|---|---|",
    ]
    matrix.extend(f"|{key}|{value['status']}|{value['note']}|" for key, value in stages.items())
    matrix.extend(["", "各項目の証拠パスはCOMPLETION_MATRIX.jsonを参照。研究目標の全条件達成を示す表ではない。", ""])
    (root / "COMPLETION_MATRIX.ja.md").write_text("\n".join(matrix), encoding="utf-8")
    lines = [
        "# Gemma 4 全205三値化・追加検証報告",
        "",
        f"更新: {now.astimezone().isoformat(timespec='seconds')}",
        "",
        "## 判定",
        "",
        "実装・runtime・保存形式とモデル品質を別々に判定する。新final_testは開封していない。",
        "",
        "|項目|判定|",
        "|---|---|",
        f"|追加検証の実行|{'進行中: ' + ', '.join(incomplete) if incomplete else '登録した追加検証を実行済み'}|",
        "|量子化数学|追加のrank0・gradcheck・境界・非有限値等を含む26テストPASS|",
        "|新runtime|連続10対別process 5+5、615変数の勾配・更新状態完全一致|",
        f"|BF16 devの追加再測定|{read(root / 'BF16_DEV_REPLAY_REPORT.json').get('status', '未実施')}|",
        "|保存形式|元1024更新候補で、元205対象BF16 tensorと学習状態を読まない組立てのlogits・対象外hashが一致。追加候補の通常loaderでの再読込はARTIFACT_REPORT.json参照|",
        "|packed性能|未実装・今回の対象外|",
        "|全工程3学習seed|未達。今回の43/44は同じseed42 window初期値からの共同調整|",
        "|final_test|封印継続。dev合格と候補凍結、明示許可が必要|",
        "",
        "## 新dev",
        "",
        "|候補|英PPL|日PPL|指示正答率 (%)|collapse|判定|",
        "|---|---:|---:|---:|---:|---|",
        "|matched BF16|949.591745|1769.886862|40.625 (26/64)|0|参照|",
        "|前campaign 1024更新|854.839305|1296.309906|4.6875 (3/64)|1|FAIL_QUALITY|",
    ]
    for item in evaluations:
        v = item["summary"]
        lines.append(
            f"|{item['label']}|{v['general_ppl']:.6f}|{v['japanese_ppl']:.6f}|{v['instruction_score']:.4f}|{v['collapse_count']}|{item['status']}|"
        )
    lines += [
        "",
        "判定は丸め前の数値で、英日PPL各1.02以下・指示低下2ポイント以内・collapse=0・composite>0の全条件を適用。",
        "",
        "## 旧v4/v5回帰",
        "",
        "元の1024-update hard候補を新しいmatched BF16と比較し、両方FAIL_QUALITY。v4は候補指示6/64対BF16 37/64、v5は4/64対38/64。両splitでPPLは改善しcollapse=0だが、指示とcompositeが不合格。REGRESSION_REPORT.json参照。",
        "",
        "## 共有K/V canary",
        "",
        "|window|枝|初期held誤差|最終held誤差|tokens|hard tokens|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in canaries:
        lines.append(
            f"|{row['window_layers']}|{row['arm']}|{row['initial_held_output_relative_mse']:.6f}|{row['final_held_output_relative_mse']:.6f}|{row['processed_nonpad_tokens']}|{row['hard_only_nonpad_tokens']}|"
        )
    lines += [
        "",
        "各枝train8/held4、8更新。元のGemma forwardを使い、共有K/Vのstudentオブジェクト同一性、変数別gradient/update norm、margin、train/held gapを保存。12–15層ではproducerを学習し、16–19層ではwindow外producerを凍結BF16のまま同一forward内で計算する。後者は量子化済みupstream全体の追加学習ではない。60 epochや論文再現、全205品質合格の証拠ではない。",
        "",
        "## 教師文脈比較",
        "",
        "32のtrain親（英日×text/QA各8）から固定BF16が774 tokenを生成。EOS率68.75%。生成列と実際に出たEOSを保存し、QA thinking=falseを維持。教師回答を正解とは見なさず、behavior targetとしてそのまま使用。",
        "",
        "両枝のinput non-pad tokenは24,576、各言語/taskは6,144。control178更新・scored4,803 token、generated185更新・scored4,013 token。各親の反復数を均等に近づける整数和で予算を合わせ、系列の切詰めは行わない。異なる更新数・回答token数を同一とは扱わない。",
        "",
        "生成前の親/本文/元passage、生成後の全文とcompletion単体を既存opened materialと照合。qualityファイルのcalibration文に近似一致した1親を、生成前に固定順の次の適格親へ置換。sealed finalの本文は読まず、既存split metadataだけを参照。近似監査はNFKC・先頭1024文字の5-gram Jaccardで、意味的重複の完全排除は保証しない。",
        "",
        "## 実装・失敗の記録",
        "",
        "共有canary Aのfull-forwardとprefix-only初回はVRAM上限で0更新停止。未使用の凍結後半層をCPUへ退避し、local/full prefixの完全一致を確認して再実行。モデル・group・rank・gateを変更していない。",
        "外部producerのB枝も同じVRAM上限で初回forward中に0更新停止。CPU saved-activation方式は、既存B枝の8更新とloss・gradient/update norm・最終trainables・hard probeが完全一致した後で外部producer B/Cへ適用した。GPU演算・dtype・入力・上限は同じ。旧K/V観測に欠けていた層番号等3項目は、既知の12–15層schemaだけ明示対応して再監査した。数値条件は緩和していない。失敗ログ・旧コード・旧出力を保持。OUTSIDE_KV_OFFLOAD_AMENDMENT.json、OUTSIDE_KV_METADATA_AUDIT.json、SAVED_ACTIVATION_OFFLOAD_GATE_V2.json参照。"
        if offload_amendment and not incomplete
        else "外部producerのCPU saved-activation再試行は登録した同一性ゲートに従う。実行状況はOUTSIDE_KV_OFFLOAD_AMENDMENT.jsonとphase8_jobs.status.jsonを参照。"
        if offload_amendment
        else "",
        "",
        "旧hash固定v1のexp overflow/underflow検出不足は、新しいfinite guardで拒否。rank0ではmuを明示固定しscale/thresholdのみ学習可能にした。checkpointは2スロット＋最後に参照更新。同じ最終cursorからの書出し再開も実装。旧コード・旧checkpoint・Ollama・automation状態を保持した。",
        "",
        "## 資源",
        "",
        f"前campaign＋今回の記録済みoptimization tokens: {resources['cumulative_recorded_nonpad_tokens']:,}。稼働artifact: {resources['cumulative_active_bytes'] / 2**30:.3f} GiB。固定停止線96 GiB、上限120 GiB。詳細はRESOURCE_LEDGER_FOLLOWUP.json。",
        f"今回の追加学習・canary・再現性検証の計: {resources['followup_total_nonpad_tokens']:,} / 400,000 token。4候補の学習wall合計: {sum(value or 0 for value in resources['training_wall_seconds_by_candidate'].values()) / 3600:.3f}時間。更新時のGPU allocator peakとCPU RSS標本は別々に保存し、連続計測やGPU kernel時間とは区別する。",
        "",
        "## 残る条件",
        "",
        "全工程を異なる初期化seedで反復した科学的受入、未開封final_test、native packed性能は未達。今回の共同調整seed比較を、それらの代替として数えない。品質の低下原因・最適rank・収束はこの短い比較だけでは確定できない。",
        "元のseed42 pilotはcacheの固定順。追加43/44は同じ先頭1,024系列を各seedでshuffleする比較で、3本すべてに同じshuffle処理を適用した試験ではない。",
        "",
        "## 証拠",
        "",
        "RUN_MANIFEST.json、RUNTIME_CONTRACT_REPORT.json、MATH_VALIDATION.json、ARTIFACT_REPORT.json、ABLATION_REPORT.json、REGRESSION_REPORT.json、FRESH_RELOAD_REPORT.json、DATA_ABLATION_BUDGET.json、RESOURCE_LEDGER_FOLLOWUP.jsonと個別reportを参照。",
        "元の停止済みCayley campaignはBLOCKED_RUNTIME_EQUIVALENCEのまま。この追加検証は独立したno-rotation recipeである。",
        "",
    ]
    name = "FINAL_REPORT.ja.md" if not incomplete else "LIVE_REPORT.ja.md"
    (root / name).write_text("\n".join(lines), encoding="utf-8")
    status_lines = [
        "# 追加検証の進捗",
        "",
        f"更新: {now.astimezone().isoformat(timespec='seconds')}",
        "",
        "|実験|学習状態|更新|non-pad token|dev判定|",
        "|---|---|---:|---:|---|",
    ]
    quality_by_label = {item["label"]: item["status"] for item in evaluations}
    for label, value in progress.items():
        stage = (
            "学習・保存・独立評価2回済み"
            if label in finished_labels
            else "学習・保存・初回評価済み"
            if label in quality_by_label
            else value.get("status", "待機")
        )
        status_lines.append(
            f"|{label}|{stage}|{len(value.get('updates', []))}|{value.get('processed_nonpad_tokens', 0):,}|{quality_by_label.get(label, '未測定')}|"
        )
    status_lines.extend(
        [
            "",
            f"[詳細報告]({name}) / [指示の達成状況](COMPLETION_MATRIX.ja.md)",
            "",
            "Ollama併用を維持。新final_testは封印、旧Cayleyと毎時automationは停止のまま。",
            "共同調整seed43/44は同じseed42 window初期値からの比較であり、全工程の独立した3seed受入ではない。",
            "",
        ]
    )
    (root / "STATUS.ja.md").write_text("\n".join(status_lines), encoding="utf-8")
    if not incomplete:
        atomic_json(
            root / "FINAL_DELIVERY_VALIDATION.json",
            {
                "status": "VERIFICATIONS_EXECUTED",
                "quality_statuses": {v["label"]: v["status"] for v in evaluations},
                "final_test_opened": False,
                "full_pipeline_multiseed_acceptance": False,
                "contracts": contracts,
                "fresh_repeat_exact": all(row["exact_equal"] for row in repeats),
                "bf16_dev_replay": read(root / "BF16_DEV_REPLAY_REPORT.json").get("status", "MISSING"),
                "budget_checks": resources["budget_checks"],
                "preservation": evidence(root / "FINAL_PRESERVATION_AUDIT.json"),
                "report_sha256": sha256_file(root / name),
            },
        )
    print(
        json.dumps(
            {
                "report": str(root / name),
                "incomplete": incomplete,
                "active_gib": sum(byte_counts.values()) / 2**30,
                "main_tokens": main_tokens,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    report(parser.parse_args().root)
