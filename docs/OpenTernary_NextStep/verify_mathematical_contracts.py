#!/usr/bin/env python3
"""CPU mathematical probes. NOT a Gemma trainer or a GPU/reproducibility proof.

Original reference implementation, informed by the equations cited in the report.
Run: python verify_mathematical_contracts.py --output mathematical_results.json
Requires: Python >=3.10, numpy, torch. No network, model, or dataset download.
"""
from __future__ import annotations
import argparse
import json
import math
import platform
import tempfile
from pathlib import Path
import numpy as np
import torch


def hard_trits(z: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Strict comparisons; values exactly at either boundary map to zero."""
    if not torch.isfinite(z).all() or not torch.isfinite(threshold).all():
        raise ValueError("Non-finite inputs")
    if not (threshold > 0).all():
        raise ValueError("Threshold must be positive")
    return torch.where(z > threshold, 1, torch.where(z < -threshold, -1, 0)).to(torch.int8)


def smooth_trits(z: torch.Tensor, sharpness: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """CAT-Q Eq.5 mathematical function, not its unreleased training recipe."""
    return (torch.tanh(sharpness * (z - threshold)) +
            torch.tanh(sharpness * (z + threshold))) / (2 * torch.tanh(sharpness))


def kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (p.log() - q.log())).sum()


def main() -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dtype = torch.float64
    result: dict = {"scope": "synthetic CPU mathematics ONLY; no Gemma weights or ROCm execution",
                   "python": platform.python_version(), "torch": torch.__version__, "device": "cpu"}
    # 1. Decision modulation and a pre-quantizer low-rank update do NOT require
    #    an inference offset or an external low-rank residual.
    W = torch.randn(8, 256, dtype=dtype) * .08
    A = torch.randn(4, 256, dtype=dtype) * .01
    B = torch.randn(8, 4, dtype=dtype) * .01
    Wp = W + B @ A
    g = Wp.reshape(-1, 128)
    mu0 = g.mean(-1, keepdim=True)
    alpha0 = (g-mu0).abs().mean(-1, keepdim=True).clamp_min(1e-8)
    mu = mu0 + .2 * alpha0
    alpha = .95 * alpha0
    delta = torch.full_like(alpha, .63)
    T = hard_trits((g-mu)/alpha, delta)
    Wq = (T.to(dtype) * alpha).reshape_as(W)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'toy_trits.npz'
        np.savez(path, codes=T.numpy(), scales=alpha.numpy(), shape=np.array(W.shape), group_size=np.array(128))
        with np.load(path, allow_pickle=False) as data:
            restored = torch.from_numpy(data['codes']).to(dtype) * torch.from_numpy(data['scales'])
            restored = restored.reshape(tuple(int(v) for v in data['shape']))
    assert torch.equal(Wq, restored)
    result['trits_scales_only_roundtrip'] = {"pass": True, "max_abs": float((Wq-restored).abs().max()),
        "saved_keys": ["codes", "scales", "shape", "group_size"],
        "inference_mu_or_lora": False}
    # 2. Smooth function limits away from exact decision boundaries.
    z = torch.tensor([-1.2, -.7, -.3, 0., .3, .7, 1.2], dtype=dtype)
    d = torch.tensor(.5, dtype=dtype)
    ident_error = float((smooth_trits(z, torch.tensor(1e-5, dtype=dtype), d)-z).abs().max())
    hard_error = float((smooth_trits(z, torch.tensor(100., dtype=dtype), d)-hard_trits(z,d)).abs().max())
    boundary_soft = float(smooth_trits(torch.tensor(.5,dtype=dtype),torch.tensor(100.,dtype=dtype),d))
    assert ident_error < 1e-8 and hard_error < 1e-12
    assert boundary_soft == .5 and hard_trits(torch.tensor(.5,dtype=dtype),d).item() == 0
    result['smooth_limits_and_boundary_caveat'] = {"pass": True, "identity_max_abs": ident_error,
        "hard_max_abs_away_from_boundaries": hard_error,
        "smooth_at_positive_boundary": boundary_soft, "canonical_hard_at_boundary": 0,
        "note": "The hard limit at the exact threshold needs an explicit tie contract."}
    # 3. Analytical/autograd gradients of the SMOOTH objective only.
    z0 = torch.randn(3,4,dtype=dtype,requires_grad=True)*.3
    s0 = torch.tensor(2.,dtype=dtype,requires_grad=True)
    d0 = torch.tensor(.5,dtype=dtype,requires_grad=True)
    checked = torch.autograd.gradcheck(smooth_trits,(z0,s0,d0),eps=1e-6,atol=1e-5,rtol=1e-4)
    assert checked
    result['smooth_gradcheck'] = {"pass": bool(checked),
        "note": "This does not validate an STE as the mathematical derivative of hard rounding."}
    # 4. Input rotation vs inverse-folded weight, including gradients, FP64.
    R = torch.linalg.qr(torch.randn(16,16,dtype=dtype)).Q.detach()
    x0 = torch.randn(7,16,dtype=dtype)
    q0 = torch.randn(9,16,dtype=dtype)
    x1=x0.clone().requires_grad_(); q1=q0.clone().requires_grad_()
    y1=(x1@R)@q1.T
    gx1,gq1=torch.autograd.grad(y1.square().mean(),(x1,q1))
    x2=x0.clone().requires_grad_(); q2=q0.clone().requires_grad_()
    y2=x2@(q2@R.T).T
    gx2,gq2=torch.autograd.grad(y2.square().mean(),(x2,q2))
    forward_error=float((y1-y2).detach().abs().max())
    gradient_error=max(float((gx1-gx2).abs().max()),float((gq1-gq2).abs().max()))
    assert forward_error < 1e-12 and gradient_error < 1e-12
    result['inverse_fold_fp64_identity']={"pass": True, "forward_max_abs":forward_error,
        "gradient_max_abs":gradient_error, "note":"New finite-precision execution order; not a bitwise ROCm fix."}
    # 5. Coarsening the tail loses the conditional-tail KL.
    p=torch.tensor([.6,.39,.01],dtype=dtype)
    q=torch.tensor([.6,.01,.39],dtype=dtype)
    pc=torch.stack([p[0],p[1:].sum()]); qc=torch.stack([q[0],q[1:].sum()])
    coarse=float(kl(pc,qc)); exact=float(kl(p,q))
    missing=float(p[1:].sum()*kl(p[1:]/p[1:].sum(),q[1:]/q[1:].sum()))
    assert abs(exact-coarse-missing)<1e-12 and coarse==0 and exact>1
    result['coarse_tail_kl_counterexample']={"pass":True,"coarse_kl":coarse,
        "full_kl":exact,"tail_conditional_term":missing}
    # 6. A rank-one latent update can change a full-rank hard assignment matrix.
    U=torch.tensor([[.49,0.,0.],[0.,.49,0.],[0.,0.,.49]],dtype=dtype)
    update=torch.full_like(U,.02)
    code_delta=hard_trits(U+update,d).to(dtype)-hard_trits(U,d).to(dtype)
    rank_update=int(torch.linalg.matrix_rank(update)); rank_code=int(torch.linalg.matrix_rank(code_delta))
    assert rank_update==1 and rank_code==3
    result['low_rank_update_not_low_rank_code_change']={"pass":True,
        "latent_update_rank":rank_update,"hard_code_difference_rank":rank_code}
    # 7. Inference restoration's zero/zero LoRA buffers are NOT a training init.
    a0 = torch.zeros(2, 5, dtype=dtype, requires_grad=True)
    b0 = torch.zeros(4, 2, dtype=dtype, requires_grad=True)
    target = torch.randn(4, 5, dtype=dtype)
    ga0, gb0 = torch.autograd.grad(((b0@a0-target)**2).sum(), (a0,b0))
    a1 = torch.randn(2, 5, dtype=dtype, requires_grad=True)
    b1 = torch.zeros(4, 2, dtype=dtype, requires_grad=True)
    ga1, gb1 = torch.autograd.grad(((b1@a1-target)**2).sum(), (a1,b1))
    assert ga0.count_nonzero()==0 and gb0.count_nonzero()==0 and gb1.norm()>0
    result['lora_initialization_gradient_check']={"pass":True,
        "both_zero_A_grad_norm":float(ga0.norm()), "both_zero_B_grad_norm":float(gb0.norm()),
        "random_A_zero_B_first_B_grad_norm":float(gb1.norm()),
        "note":"This is a generic calculus check, not a claim that the user's trainer has this bug."}
    # 8. Strict target arithmetic, derived only from the supplied acceptance rule.
    ppl_budget=math.log(1.02)
    em_one_loss=100/64
    each_language_min_improvement=(.30*(em_one_loss/100))/.70
    result['fixed_gate_arithmetic']={"nll_increase_budget_nats":ppl_budget,
        "one_lost_answer_pp":em_one_loss,
        "equal_ppl_improvement_needed_for_positive_composite_if_one_answer_lost":each_language_min_improvement,
        "note":"Strict greater-than for positive composite; not a replacement acceptance rule."}
    result['all_contract_tests_passed']=True
    result['gemma_quality_tested']=False
    result['rocm_runtime_equivalence_tested']=False
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('mathematical_results.json'))
    args=parser.parse_args()
    output=main()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2))
