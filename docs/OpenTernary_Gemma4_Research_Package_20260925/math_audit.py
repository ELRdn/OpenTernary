"""CPU-only mathematical checks. These are NOT Gemma/Bonsai quality experiments.
Run: python math_audit.py --out math_audit_results.json
Requires NumPy; never downloads models or changes the user's repository.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np


def exact_symmetric_ternary(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Global Euclidean optimum for one group: min_{s>=0,t in {-1,0,1}^G} ||w-st||².
    Sorting |w| and checking all nonzero support sizes avoids exponential search.
    This does NOT solve correlated-activation or network-level optimization.
    """
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or not np.isfinite(w).all():
        raise ValueError('Expected a finite, nonempty one-dimensional group')
    order = np.argsort(-np.abs(w), kind='stable')
    prefix = np.cumsum(np.abs(w[order]))
    k = int(np.argmax(prefix * prefix / np.arange(1, w.size + 1))) + 1
    scale = float(prefix[k - 1] / k)
    codes = np.zeros(w.size, dtype=np.int8)
    if scale:
        codes[order[:k]] = np.sign(w[order[:k]]).astype(np.int8)
    return codes, scale


def brute_force_optimum(w: np.ndarray) -> float:
    best = float(w @ w)
    for pattern in itertools.product((-1, 0, 1), repeat=w.size):
        t = np.asarray(pattern, dtype=float)
        denominator = float(t @ t)
        s = max(0.0, float(w @ t) / denominator) if denominator else 0.0
        best = min(best, float(np.square(w - s * t).sum()))
    return best


def run() -> dict:
    rng = np.random.default_rng(20260925)
    r, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    covariance = np.diag([1.0, 4.0, 9.0, 16.0])
    rotated_covariance = r.T @ covariance @ r
    eig_error = float(np.max(np.abs(np.linalg.eigvalsh(rotated_covariance)
                                   - np.linalg.eigvalsh(covariance))))
    assert eig_error < 1e-12
    assert not np.allclose(rotated_covariance, np.eye(4))

    c = np.diag([100.0, 1.0])
    error_a = np.array([0.1, 0.0])
    error_b = np.array([0.0, 0.2])
    euclidean = [float(error_a @ error_a), float(error_b @ error_b)]
    output_errors = [float(error_a @ c @ error_a), float(error_b @ c @ error_b)]
    assert euclidean[0] < euclidean[1] and output_errors[0] > output_errors[1]

    max_solver_error = 0.0
    for _ in range(12):
        w = rng.normal(size=7)
        q, s = exact_symmetric_ternary(w)
        value = float(np.square(w - s * q).sum())
        max_solver_error = max(max_solver_error, abs(value - brute_force_optimum(w)))
    assert max_solver_error < 1e-10
    gaussian = rng.normal(size=(4096, 128))
    absmean_s = np.mean(np.abs(gaussian), axis=-1, keepdims=True)
    absmean_q = np.clip(np.rint(gaussian / absmean_s), -1, 1)
    absmean_relative_mse = float(np.square(gaussian - absmean_s * absmean_q).sum()
                                 / np.square(gaussian).sum())
    exact_error = 0.0
    for w in gaussian:
        q, s = exact_symmetric_ternary(w)
        exact_error += float(np.square(w - s * q).sum())
    exact_relative_mse = exact_error / float(np.square(gaussian).sum())
    assert exact_relative_mse <= absmean_relative_mse

    # Different upstream flows: fitting W on X_student is not fitting the fixed teacher output.
    xt = rng.normal(size=(1024, 2))
    xs = 0.7 * xt
    w = np.array([1.0, -1.0])
    yt = xt @ w
    same_input_mse = float(np.mean(np.square(xs @ w - yt)))
    student_w = w / 0.7  # still a single scale times the same ternary signs
    fixed_teacher_mse = float(np.mean(np.square(xs @ student_w - yt)))
    assert fixed_teacher_mse < 1e-28 and same_input_mse > 0.01

    # Fixed codes with two groups: solve all scales together, preserving off-diagonal C.
    x = rng.normal(size=(2048, 4))
    x[:, 2] = 0.8 * x[:, 0] + 0.2 * x[:, 2]
    q = np.array([1.0, -1.0, 1.0, 1.0])
    w = np.array([0.8, -1.1, 1.7, 0.5])
    a = np.stack([x[:, :2] @ q[:2], x[:, 2:] @ q[2:]], axis=-1)
    y = x @ w
    scale_joint = np.linalg.solve(a.T @ a, a.T @ y)
    assert (scale_joint > 0).all()  # general production solver must enforce nonnegative constraints
    scale_weight_only = np.array([w[:2] @ q[:2] / 2, w[2:] @ q[2:] / 2])
    mse_weight_only = float(np.mean(np.square(a @ scale_weight_only - y)))
    mse_joint = float(np.mean(np.square(a @ scale_joint - y)))
    assert mse_joint <= mse_weight_only

    # Train-only low-rank factors are INSIDE rounding, not an inference residual.
    u0 = rng.normal(size=(8, 8))
    a_lr = rng.normal(scale=0.15, size=(8, 2))
    b_lr = rng.normal(scale=0.15, size=(2, 8))
    scale = np.full((8, 2, 1), 0.8)
    q_final = np.clip(np.rint(u0 + a_lr @ b_lr), -1, 1).astype(np.int8)
    weight = (q_final.reshape(8, 2, 4) * scale).reshape(8, 8)
    x_test = rng.normal(size=(16, 8))
    before_export = x_test @ weight.T
    # Evaluation reload uses only codes/scales; u0, A, B are NOT inputs to reload.
    reloaded_weight = (q_final.copy().reshape(8, 2, 4) * scale.copy()).reshape(8, 8)
    export_max_error = float(np.abs(before_export - x_test @ reloaded_weight.T).max())
    assert export_max_error == 0.0 and set(np.unique(q_final)) <= {-1, 0, 1}

    coverage = 0.359605
    selected_bpw = 2.0 + 32.0 / 128.0
    whole_bpw = 16.0 * (1.0 - coverage) + selected_bpw * coverage
    return {
        'scope': 'Synthetic NumPy float64 mathematics only; no Gemma/Bonsai execution or quality evidence',
        'seed': 20260925,
        'orthogonal_rotation': {'covariance_eigenvalue_max_error': eig_error, 'whitened': False},
        'proxy_ranking_counterexample': {'euclidean_errors_A_B': euclidean, 'activation_errors_A_B': output_errors},
        'exact_group_solver': {'groups_checked_exhaustively': 12, 'group_size': 7,
                               'max_objective_difference': max_solver_error,
                               'gaussian_G128_absmean_relative_mse': absmean_relative_mse,
                               'gaussian_G128_exact_relative_mse': exact_relative_mse},
        'cross_input_reconstruction': {'same_input_fit_teacher_mse': same_input_mse,
                                       'fixed_teacher_fit_mse': fixed_teacher_mse},
        'joint_scale_fit': {'weight_only_mse': mse_weight_only, 'joint_activation_mse': mse_joint,
                            'joint_scales': scale_joint.tolist()},
        'inside_quantizer_low_rank_export': {'max_error': export_max_error, 'code_values': np.unique(q_final).tolist()},
        'nominal_weight_only_accounting': {'assumed_target_fraction': coverage,
                                          'selected_bpw': selected_bpw, 'whole_model_bpw': whole_bpw,
                                          'bf16_size_reduction_fraction': 1 - whole_bpw / 16,
                                          'bf16_compression_factor': 16 / whole_bpw},
        'ppl_two_percent_limit_in_nats_per_token': float(np.log(1.02)),
        'all_assertions_passed': True,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('math_audit_results.json'))
    args = parser.parse_args()
    result = run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
