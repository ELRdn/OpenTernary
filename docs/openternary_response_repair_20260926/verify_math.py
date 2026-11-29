"""CPU-only mathematical diagnostics; this is NOT a Gemma training/evaluation run.

Run: python verify_math.py --output evidence/math_results.json
Dependencies: numpy, torch. All arrays below are synthetic, with a fixed seed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


def quantize(v: np.ndarray, mu: float, scale: float, threshold: float) -> np.ndarray:
    if scale <= 0 or threshold <= 0:
        raise ValueError("scale and threshold must be positive")
    return np.clip(np.rint((v - mu) / scale * 0.5 / threshold), -1, 1).astype(np.int8)


def main(output: Path) -> None:
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    results: dict[str, Any] = {
        "scope": "Synthetic CPU mathematics only; no Gemma weights, GPU, quality dataset, or training run loaded.",
        "seed": 42,
        "tests": {},
    }
    t = results["tests"]

    # A monotone threshold function cannot reorder a fixed group's latent weights.
    g = 6
    vals = np.arange(g, dtype=np.float64)
    cuts = np.array([-0.5, *[i + 0.5 for i in range(g - 1)], g - 0.5])
    found: set[tuple[int, ...]] = set()
    for i in range(g + 1):
        for j in range(i, g + 1):
            lower, upper = float(cuts[i]), float(cuts[j])
            if i == j:
                lower -= 0.1
                upper += 0.1
            mu = (lower + upper) / 2
            # Quantizer's decision boundaries are mu +/- scale * threshold.
            q = quantize(vals, mu, 1.0, (upper - lower) / 2)
            assert np.all(np.diff(q) >= 0)
            found.add(tuple(int(z) for z in q))
    exhaustive = {p for p in itertools.product((-1, 0, 1), repeat=g)
                  if all(p[i] <= p[i + 1] for i in range(g - 1))}
    assert found == exhaustive
    assert len(found) == math.comb(g + 2, 2)
    for _ in range(1000):
        v = np.random.normal(size=128)
        q = quantize(v, np.random.normal(), float(np.exp(np.random.normal())),
                     float(np.exp(np.random.normal())))
        assert np.all(np.diff(q[np.argsort(v)]) >= 0)
    t["fixed_latent_monotone_pattern_bound"] = {
        "passed": True, "exhaustive_small_group": g,
        "enumerated_patterns": len(found),
        "g128_upper_bound": math.comb(130, 2),
        "g128_all_ternary_patterns": str(3 ** 128),
        "g128_all_ternary_patterns_scientific": f"{3 ** 128:.8e}",
        "conditions": "Fixed latent V; one shared center and positive scale/threshold per group; no per-weight trainable offsets.",
        "limitation": "This counts code patterns in a fixed ordering, not effective precision or achievable language quality.",
    }

    # A rank-1 latent update (on one row) can break that fixed ordering.
    v = np.array([-2., -1., 1., 2.])
    target = np.array([1, -1, 0, 1], dtype=np.int8)
    assert np.any(np.diff(target) < 0)
    new_v = target.astype(np.float64) * 2
    a = (new_v - v)[None, :]
    b = np.ones((1, 1))
    actual = quantize((v[None, :] + b @ a)[0], 0., 2., 0.5)
    assert np.array_equal(actual, target)
    t["latent_update_can_change_ordering"] = {
        "passed": True, "fixed_v": v.tolist(), "desired_codes": target.tolist(),
        "codes_after_synthetic_rank1_update": actual.tolist(),
        "limitation": "One synthetic row is not evidence rank 1/8 suffices for Gemma.",
    }

    # Tiny KL can coexist with a different greedy output at a near tie.
    p = np.array([0.5001, 0.4999], dtype=np.float64)
    q = p[::-1].copy()
    kl = float(np.sum(p * (np.log(p) - np.log(q))))
    assert p.argmax() != q.argmax() and kl < 1e-6
    t["small_kl_does_not_guarantee_greedy_match"] = {
        "passed": True, "teacher": p.tolist(), "student": q.tolist(),
        "teacher_to_student_kl_nats": kl,
        "teacher_argmax": int(p.argmax()), "student_argmax": int(q.argmax()),
    }

    # Sufficient (not necessary) top-1 certificate for a *given* shared prefix.
    checked = 0
    for _ in range(1000):
        z = np.random.normal(size=32)
        ordered = np.sort(z)
        margin = float(ordered[-1] - ordered[-2])
        perturbation = np.random.uniform(-0.49 * margin, 0.49 * margin, z.shape)
        assert np.max(np.abs(perturbation)) < margin / 2
        assert np.argmax(z) == np.argmax(z + perturbation)
        checked += 1
    t["greedy_margin_sufficient_condition"] = {
        "passed": True, "synthetic_prefixes_checked": checked,
        "condition": "2 * max_abs(student_logits - teacher_logits) < teacher_top1_margin",
        "limitation": "Only for identical prefixes/vocab/logit processing; no unseen-prompt guarantee. An additive constant may be centered first.",
    }

    # Mask by positions, not by token identity when pad and EOS share an ID.
    eos_and_pad = 2
    ids = torch.tensor([[9, 10, 11, 21, 22, eos_and_pad, eos_and_pad, eos_and_pad]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    completion = torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    labels = ids.clone()
    labels[~(attention & completion)] = -100
    shifted_labels = labels[:, 1:]
    assert (shifted_labels != -100).sum().item() == 3
    assert labels[0, 5].item() == eos_and_pad
    naive = labels.clone()
    naive[ids == eos_and_pad] = -100
    assert (naive[:, 1:] != -100).sum().item() == 2
    losses = torch.tensor([[0., 0., 1., 2., 3., 0., 0.]], dtype=torch.float64)
    selected = shifted_labels != -100
    assert (losses[selected].sum() / selected.sum()).item() == 2.0
    t["completion_mask_preserves_real_stop_token"] = {
        "passed": True, "correct_supervised_tokens_including_stop": 3,
        "incorrect_identity_mask_supervised_tokens": 2,
        "synthetic_only": True,
        "note": "Read actual pinned model stop IDs; the value 2 is only a toy fixture.",
    }

    # A short completion's influence can be diluted by a long prompt.
    t["prompt_loss_dilution_example"] = {
        "passed": True, "prompt_tokens": 1000, "answer_tokens_including_stop": 5,
        "answer_fraction_in_all_token_mean": 5 / 1005,
        "note": "Hypothetical loss weighting, not measured OpenTernary mask statistics.",
    }

    # Full-vocabulary KL chunking: global normalization, never local-chunk normalization.
    zt = torch.randn(3, 37, dtype=torch.float64)
    zs = torch.randn(3, 37, dtype=torch.float64, requires_grad=True)
    lt, ls = torch.log_softmax(zt / 2, -1), torch.log_softmax(zs / 2, -1)
    reference = (lt.exp() * (lt - ls)).sum(-1).mean() * 4
    denom_t = torch.logsumexp(zt / 2, -1, keepdim=True)
    denom_s = torch.logsumexp(zs / 2, -1, keepdim=True)
    chunk_loss = torch.tensor(0., dtype=torch.float64)
    for start in range(0, 37, 8):
        lpt = zt[:, start:start + 8] / 2 - denom_t
        lps = zs[:, start:start + 8] / 2 - denom_s
        chunk_loss = chunk_loss + (lpt.exp() * (lpt - lps)).sum(-1).mean() * 4
    g0 = torch.autograd.grad(reference, zs, retain_graph=True)[0]
    g1 = torch.autograd.grad(chunk_loss, zs)[0]
    assert torch.allclose(reference, chunk_loss, atol=1e-12, rtol=0)
    assert torch.allclose(g0, g1, atol=1e-12, rtol=0)
    t["globally_normalized_chunk_kl"] = {
        "passed": True, "loss_difference": float(abs(reference.detach() - chunk_loss.detach())),
        "gradient_max_abs_difference": float((g0 - g1).abs().max()),
    }

    # Toy exported codes/scales are sufficient; learned center/A/B need not be retained.
    w = np.random.normal(size=(4, 128)).astype(np.float32)
    scales = (np.mean(np.abs(w), axis=1) + 1e-6).astype(np.float32)
    codes = np.stack([quantize(w[i], 0.1, float(scales[i]), 0.55) for i in range(4)])
    reconstructed = codes.astype(np.float32) * scales[:, None]
    payload = {"codes": codes.tolist(), "scales": scales.tolist(), "shape": [4, 128]}
    reloaded = json.loads(json.dumps(payload))
    after = np.asarray(reloaded["codes"], dtype=np.int8).astype(np.float32) * np.asarray(reloaded["scales"], dtype=np.float32)[:, None]
    assert np.array_equal(reconstructed, after)
    t["hard_bundle_has_no_train_only_residual"] = {
        "passed": True, "exact_reconstruction": True,
        "note": "Toy JSON roundtrip is not the real campaign safetensors roundtrip.",
    }

    # Report's fixed quality gate, computed from full-precision printed values.
    bf_en, bf_ja, c_en, c_ja = 949.591745, 1769.886862, 854.839305, 1296.309906
    bf_correct, c_correct, n = 26, 3, 64
    min_correct = min(k for k in range(n + 1) if (bf_correct - k) / n * 100 <= 2)
    en_change, ja_change = c_en / bf_en - 1, c_ja / bf_ja - 1
    ins_diff = (c_correct - bf_correct) / n * 100
    composite = -.35 * en_change - .35 * ja_change + .30 * ins_diff / 100
    assert min_correct == 25
    assert math.isclose(composite, 0.020762449, abs_tol=1e-9)
    decision = {
        "input_source": "FINAL_REPORT.ja.md, current campaign dev table",
        "bf16": {"english_ppl": bf_en, "japanese_ppl": bf_ja, "correct": bf_correct, "total": n},
        "candidate": {"english_ppl": c_en, "japanese_ppl": c_ja, "correct": c_correct, "collapse": 1},
        "ppl_change_percent": {"english": 100 * en_change, "japanese": 100 * ja_change},
        "instruction_change_percentage_points": ins_diff,
        "composite_recomputed": composite,
        "minimum_correct_to_meet_instruction_gate": min_correct,
        "net_additional_correct_needed": min_correct - c_correct,
        "english_ppl_maximum": bf_en * 1.02,
        "japanese_ppl_maximum": bf_ja * 1.02,
        "ppl_headroom_over_current_percent": {
            "english": 100 * (bf_en * 1.02 / c_en - 1),
            "japanese": 100 * (bf_ja * 1.02 / c_ja - 1),
        },
        "max_nll_increase_from_current": {
            "english": math.log(bf_en * 1.02 / c_en),
            "japanese": math.log(bf_ja * 1.02 / c_ja),
        },
        "pilot_average_nonpad_tokens_per_update": 164325 / 1024,
        "calibration_sequence_fraction_visited": 1024 / 2028,
        "artifact_quota_remaining_gib_reported": 120 - 80.490,
        "verdict": "FAIL_QUALITY; positive composite cannot override instruction/collapse gates",
    }
    t["fixed_gate_recomputed"] = {"passed": True, **decision}
    results["all_tests_passed"] = all(row["passed"] for row in t.values())
    results["test_count"] = len(t)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output.with_name("decision_metrics.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tests": len(t), "passed": results["all_tests_passed"], "output": str(output), "decision": decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "evidence" / "math_results.json")
    args = parser.parse_args()
    main(args.output)
