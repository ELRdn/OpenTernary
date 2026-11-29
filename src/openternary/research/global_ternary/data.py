"""Token windows and answer-only masks for the frozen global campaign."""

from __future__ import annotations

from typing import Any

import torch


def token_windows(
    row: dict[str, str], processor: Any, *, length: int, max_windows: int
) -> list[dict[str, torch.Tensor]]:
    if length < 8 or max_windows < 1:
        raise ValueError("invalid token window limit")
    if row["kind"] == "text":
        ids = processor.tokenizer(row["text"], return_tensors="pt", truncation=False)["input_ids"][0]
        windows = []
        for begin in range(0, ids.numel() - 1, length - 1):
            window = ids[begin : begin + length]
            if window.numel() < 2:
                break
            loss_mask = torch.ones(window.numel(), dtype=torch.bool)
            loss_mask[-1] = False
            windows.append({"input_ids": window, "attention_mask": torch.ones_like(window), "loss_mask": loss_mask})
            if len(windows) == max_windows:
                break
        return windows
    if row["kind"] != "qa":
        raise ValueError(f"unsupported training kind: {row['kind']}")
    user = {"role": "user", "content": row["text"]}
    prompt = processor.apply_chat_template(
        [user], tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False
    )["input_ids"][0]
    complete = processor.apply_chat_template(
        [user, {"role": "assistant", "content": row["answer"]}],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
        enable_thinking=False,
    )["input_ids"][0]
    if (
        complete.numel() > length
        or complete.numel() <= prompt.numel()
        or not torch.equal(complete[: prompt.numel()], prompt)
    ):
        raise ValueError(f"QA template/length mismatch: {row['id']}")
    loss_mask = torch.zeros(complete.numel(), dtype=torch.bool)
    loss_mask[prompt.numel() - 1 : complete.numel() - 1] = True
    return [{"input_ids": complete, "attention_mask": torch.ones_like(complete), "loss_mask": loss_mask}]
