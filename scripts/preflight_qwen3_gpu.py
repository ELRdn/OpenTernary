"""Exercise genuine Qwen forward/backward and CPU AdamW checkpoint replay on ROCm."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=512)
    args = parser.parse_args()
    if not 2 <= args.sequence_length <= 512 or args.output.exists():
        raise ValueError("require sequence length 2..512 and a fresh report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    started = time.monotonic()
    report: dict = {"status": "RUNNING", "torch": torch.__version__, "hip": torch.version.hip}

    def stage(name: str) -> None:
        report["stage"] = name
        report["seconds"] = time.monotonic() - started
        args.output.with_suffix(".progress.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)

    stage("gpu_ops")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required; no silent CPU fallback")
    report["device"] = torch.cuda.get_device_name(0)
    x = torch.randn(128, 128, device="cuda", requires_grad=True)
    (x @ x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.equal(x.detach().cpu().cuda(), x.detach())
    stage("load_model")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.source,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to("cuda")
        .eval()
    )
    model.config.use_cache = False
    model.requires_grad_(False)
    weight = model.model.layers[0].self_attn.q_proj.weight
    weight.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Exercise the genuine full-model loss; only one projection's optimizer state is needed here.
    model.train()
    cpu_weight = torch.nn.Parameter(weight.detach().cpu().float())
    optimizer = torch.optim.AdamW([cpu_weight], lr=2e-5, weight_decay=0)
    tokens = torch.randint(100, model.config.vocab_size - 100, (1, args.sequence_length), device="cuda")

    def update() -> float:
        weight.grad = None
        loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite full-model loss")
        loss.backward()
        if weight.grad is None or not torch.isfinite(weight.grad).all() or not weight.grad.abs().max() > 0:
            raise RuntimeError("missing/nonfinite/zero gradient")
        cpu_weight.grad = weight.grad.detach().cpu().float()
        torch.nn.utils.clip_grad_norm_([cpu_weight], 1.0)
        optimizer.step()
        with torch.no_grad():
            weight.copy_(cpu_weight.to(device=weight.device, dtype=weight.dtype))
        return float(loss.detach())

    stage("full_model_backward_cpu_optimizer")
    losses = [update()]
    checkpoint = args.output.with_suffix(".checkpoint.pt")
    torch.save(
        {
            "weight": cpu_weight.detach(),
            "optimizer": optimizer.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_gpu": torch.cuda.get_rng_state(),
        },
        checkpoint,
    )
    stage("checkpoint_replay")
    losses.append(update())
    expected = cpu_weight.detach().clone()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.no_grad():
        cpu_weight.copy_(saved["weight"])
        weight.copy_(cpu_weight.to(device=weight.device, dtype=weight.dtype))
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng_cpu"])
    torch.cuda.set_rng_state(saved["rng_gpu"])
    replay_loss = update()
    if losses[1] != replay_loss or not torch.equal(cpu_weight.detach(), expected):
        raise RuntimeError("checkpoint resume diverged")
    torch.cuda.synchronize()
    report.update(
        status="PASS",
        losses=losses,
        replay_loss=replay_loss,
        sequence_length=args.sequence_length,
        max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        checkpoint_replay_exact=True,
        scope="full Qwen loss, one trainable projection; not whole-model QAT acceptance",
    )
    stage("complete")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
