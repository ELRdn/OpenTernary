"""Report-derived budget checks and CPU-only mathematical diagnostics.

This does not load Gemma, launch training, change any resource limit, or prove
that a Gemma ternary candidate passes a quality gate. Run with Python + torch.
"""
from __future__ import annotations
import json
import math
import platform
import sys
import unittest
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def planning_numbers() -> dict[str, Any]:
    old_input = 65_536
    projected_answer = 1_340
    old_answer_min = 8_192
    generated_train = 3_426
    train_examples = 512
    rates = {'R0-F':8.22, 'R0-U':9.57, 'R1-F':15.51, 'R1-U':17.60}
    planned_steps = {'R0-F':411, 'R0-U':411, 'R1-F':203, 'R1-U':203}
    remaining = 24*3600*0.8 - 66_646.998 - 1_276.5
    one_epoch_pair = train_examples * (rates['R1-F'] + rates['R1-U'])
    # Advisory only: new authorization is required; 512 updates/arm is an assumption.
    forecast = one_epoch_pair*1.2 + 3_600
    disk_used = 108_845_656_903
    vocab = 262_144  # historical config; actual local snapshot must be checked
    return {
        'scope': 'arithmetic from supplied reports; not a live resource measurement',
        'source': 'FINAL_REPORT.ja(2).md, report dated 2026-09-27',
        'old_budget': {
            'input_tokens_per_arm': old_input,
            'projected_response_loss_positions': projected_answer,
            'response_density': projected_answer/old_input,
            'minimum_density_required_for_8192': old_answer_min/old_input,
            'response_density_multiplier_needed': old_answer_min/projected_answer,
            'extrapolated_input_for_8192_same_density': old_input*old_answer_min/projected_answer,
            'generated_train_tokens_per_example': generated_train/train_examples,
            'remaining_conservative_seconds': remaining,
            'remaining_training_seconds_from_mean_rates': {
                name:(planned_steps[name]-8)*rate for name,rate in rates.items()},
            'remaining_old_four_arm_optimization_seconds': sum((planned_steps[n]-8)*r for n,r in rates.items()),
        },
        'proposed_pair_advisory': {
            'authorization': 'NOT_GRANTED_BY_THIS_FILE',
            'assumption': 'one update per repair example with its paired replay; confirm against local scheduler',
            'repair_examples_per_arm': train_examples,
            'optimization_seconds_at_smoke_mean': one_epoch_pair,
            'forecast_seconds_20pct_training_margin_plus_1h_reserve': forecast,
            'illustrative_new_phase_cap_seconds':10*3600,
            'illustrative_80pct_stop_seconds':10*3600*0.8,
            'fits_illustrative_stop_under_assumptions': forecast < 10*3600*0.8,
            'generated_tokens_are_not_a_substitute_for_counting_actual_loss_masks':True,
        },
        'artifact_arithmetic': {
            'used_bytes':disk_used,
            'used_GiB': disk_used/2**30,
            'room_before_160GiB_stop_bytes':160*2**30-disk_used,
            'room_before_160GiB_stop_GiB':(160*2**30-disk_used)/2**30,
            'train_teacher_logits_3426_positions_bf16_GiB':generated_train*vocab*2/2**30,
            'train_teacher_logits_3426_positions_fp32_GiB':generated_train*vocab*4/2**30,
            'train_and_held_logits_4348_positions_bf16_GiB':(3426+922)*vocab*2/2**30,
            'all_65536_positions_bf16_GiB':old_input*vocab*2/2**30,
            'caveat':'logits storage only; assumes vocab and row counts, excludes metadata, replay and activation memory',
        },
        'fixed_dev_limits_from_recorded_bf16': {
            'english_ppl_max':949.591745*1.02,
            'japanese_ppl_max':1769.886862*1.02,
            'instruction_min_correct':math.ceil((26/64-0.02)*64),
            'collapse_max':0,
            'composite_must_be_strictly_positive':True,
        },
    }


def centered_certificate(teacher: torch.Tensor, student: torch.Tensor) -> tuple[bool,float,float]:
    """Sufficient top-1 certificate, not a necessary test or a learning guarantee.

    Vectors must have the same finite, post-processing vocabulary support.
    Removing one common offset does not change the student's argmax.
    """
    if teacher.ndim != 1 or student.shape != teacher.shape or teacher.numel() < 2:
        raise ValueError('expected equal 1-D logits, with at least two tokens')
    if not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
        raise ValueError('only finite common support is supported')
    top = torch.topk(teacher, 2).values
    margin = float(top[0]-top[1])
    delta = student-teacher
    offset = (delta.max()+delta.min())/2
    epsilon = float((delta-offset).abs().max())
    return margin > 2*epsilon, margin, epsilon


def masked_example_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if loss.ndim != 2 or loss.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError('expected equal [example,position] loss and boolean mask')
    count = mask.sum(dim=-1)
    if not torch.all(count > 0):
        raise ValueError('every example needs a real supervised position')
    return ((loss*mask).sum(dim=-1)/count).mean()


def full_kl(teacher: torch.Tensor, student: torch.Tensor, temperature: float=2.0, chunk:int|None=None) -> torch.Tensor:
    lt = torch.log_softmax(teacher/temperature, dim=-1)
    ls = torch.log_softmax(student/temperature, dim=-1)
    if chunk is None:
        result = (lt.exp()*(lt-ls)).sum(dim=-1)
    else:
        if chunk <= 0:
            raise ValueError('chunk must be positive')
        result = sum((lt[..., i:i+chunk].exp()*(lt[..., i:i+chunk]-ls[..., i:i+chunk])).sum(dim=-1)
                     for i in range(0, teacher.shape[-1], chunk))
    return temperature**2*result.mean()


class Diagnostics(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(27)
        torch.set_num_threads(1)

    def test_01_old_budget_cannot_finish_even_shortest_arm(self) -> None:
        old=planning_numbers()['old_budget']
        self.assertLess(old['remaining_conservative_seconds'], min(old['remaining_training_seconds_from_mean_rates'].values()))

    def test_02_input_budget_and_arbitrary_answer_minimum_conflict(self) -> None:
        old=planning_numbers()['old_budget']
        self.assertLess(old['projected_response_loss_positions'], 8192)
        self.assertGreater(old['response_density_multiplier_needed'],6.0)
        self.assertGreater(old['extrapolated_input_for_8192_same_density'],400_000)

    def test_03_answer_mean_does_not_depend_on_masked_prompt_padding(self) -> None:
        loss=torch.tensor([[1.,2.,0.],[3.,1.,4.]],dtype=torch.float64)
        mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
        original=masked_example_mean(loss,mask)
        padded=torch.cat([torch.full((2,1000),999.,dtype=torch.float64),loss],dim=1)
        pmask=torch.cat([torch.zeros((2,1000),dtype=torch.bool),mask],dim=1)
        self.assertEqual(original,masked_example_mean(padded,pmask))

    def test_04_actual_stop_position_survives_equal_pad_token_id(self) -> None:
        ids=torch.tensor([10,11,12,23,106,106,106])
        # Positions 3/4 are generated content and real stop; 5/6 are padding.
        mask=torch.tensor([False,False,False,True,True,False,False])
        positions=mask.nonzero().flatten()
        self.assertEqual(ids[positions].tolist(),[23,106])
        self.assertEqual((positions-1).tolist(),[2,3])
        self.assertNotEqual((ids!=106).sum().item(),mask.sum().item())

    def test_05_selected_head_positions_preserve_loss_and_gradient_float64(self) -> None:
        hidden=torch.randn(1,9,7,dtype=torch.float64,requires_grad=True)
        weight=torch.randn(19,7,dtype=torch.float64,requires_grad=True)
        targets=torch.tensor([3,4,2])
        positions=torch.tensor([3,5,7])
        dense=F.linear(hidden,weight)[:,positions,:]
        dloss=F.cross_entropy(dense.reshape(-1,19),targets)
        dg=torch.autograd.grad(dloss,(hidden,weight))
        selected=F.linear(hidden[:,positions,:],weight)
        sloss=F.cross_entropy(selected.reshape(-1,19),targets)
        sg=torch.autograd.grad(sloss,(hidden,weight))
        self.assertTrue(torch.allclose(dloss,sloss,atol=1e-12,rtol=1e-12))
        for x,y in zip(dg,sg): self.assertTrue(torch.allclose(x,y,atol=1e-12,rtol=1e-12))

    def test_06_margin_certificate_has_no_false_positive_on_synthetic_samples(self) -> None:
        certified=0
        for _ in range(500):
            t=torch.randn(17,dtype=torch.float64)
            s=t+torch.randn_like(t)*0.05+7.0
            passed,_,_=centered_certificate(t,s)
            if passed:
                certified+=1
                self.assertEqual(int(t.argmax()),int(s.argmax()))
        self.assertGreater(certified,0)

    def test_07_tiny_kl_can_still_reverse_top1(self) -> None:
        p=torch.tensor([0.5001,0.4999],dtype=torch.float64)
        q=p.flip(0)
        divergence=float((p*(p.log()-q.log())).sum())
        self.assertLess(divergence,1e-6)
        self.assertNotEqual(int(p.argmax()),int(q.argmax()))
        self.assertFalse(centered_certificate(p.log(),q.log())[0])

    def test_08_finite_gradient_does_not_prove_hard_code_change(self) -> None:
        a=torch.tensor(0.1,dtype=torch.float64,requires_grad=True)
        b=torch.tensor(0.1,dtype=torch.float64,requires_grad=True)
        before=0.8+a*b
        hard_before=before.detach().round().clamp(-1,1)
        ste=before+(hard_before-before).detach()
        loss=ste.square()
        loss.backward()
        self.assertGreater(abs(float(a.grad)),0)
        self.assertGreater(abs(float(b.grad)),0)
        with torch.no_grad():
            a-=1e-5*a.grad; b-=1e-5*b.grad
        after=(0.8+a*b).detach().round().clamp(-1,1)
        self.assertEqual(hard_before,after)

    def test_09_chunked_kl_preserves_global_normalizer_and_gradient(self) -> None:
        t=torch.randn(3,23,dtype=torch.float64)
        s=torch.randn_like(t).requires_grad_()
        loss=full_kl(t,s)
        g=torch.autograd.grad(loss,s)[0]
        split=full_kl(t,s,chunk=5)
        gs=torch.autograd.grad(split,s)[0]
        self.assertTrue(torch.allclose(loss,split,atol=1e-12,rtol=1e-12))
        self.assertTrue(torch.allclose(g,gs,atol=1e-12,rtol=1e-12))


if __name__=='__main__':
    out=Path(__file__).resolve().parent
    report=planning_numbers()
    report['verification_environment']={'python':platform.python_version(),'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'scope':'CPU synthetic math only, no Gemma weights'}
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Diagnostics))
    report['tests']={'run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'success':result.wasSuccessful()}
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
