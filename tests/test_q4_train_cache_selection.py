"""Q4 teacher cache selection must retain opened training modalities."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from openternary.research.global_ternary.contracts import sha256_file
from scripts.cache_gemma4_q4_projection import selected_training_rows, training_window
from scripts.fit_gemma4_q4_all_projections import read_target_rows, read_target_splits


def test_balanced_text_and_chat_rows_are_not_silently_dropped() -> None:
    rows = [
        {"id": f"{language}-{kind}-{index}", "language": language, "kind": kind, "text": "sample"}
        for index in range(3)
        for language in ("en", "ja")
        for kind in ("text", "chat")
    ]
    selected = selected_training_rows({"train": rows}, 8)
    assert {(row["language"], row["kind"]) for row in selected} == {
        ("en", "text"),
        ("ja", "text"),
        ("en", "chat"),
        ("ja", "chat"),
    }
    assert len(selected) == 8
    fresh = selected_training_rows({"train": rows}, 4, start_row=8)
    assert {row["id"] for row in fresh}.isdisjoint({row["id"] for row in selected})
    assert {row["id"] for row in fresh} == {
        "en-text-2",
        "ja-text-2",
        "en-chat-2",
        "ja-chat-2",
    }
    with pytest.raises(ValueError, match="balanced"):
        selected_training_rows({"train": rows}, 4, start_row=1)
    with pytest.raises(ValueError, match="unsupported"):
        selected_training_rows({"train": [dict(rows[0], kind="unknown")]}, 1)


def test_chat_prompt_window_uses_non_thinking_template() -> None:
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "hello"}]
            assert kwargs["add_generation_prompt"] is True
            assert kwargs["enable_thinking"] is False
            return {"input_ids": torch.tensor([[2, 3, 4]])}

    row = {"id": "sample", "kind": "chat", "language": "en", "text": "hello"}
    assert torch.equal(training_window(row, Processor()), torch.tensor([2, 3, 4]))


def test_overlong_chat_is_recorded_and_replaced_within_its_group() -> None:
    class Processor:
        def apply_chat_template(self, messages, **_kwargs):
            length = 257 if messages[0]["content"] == "long" else 3
            return {"input_ids": torch.arange(length).unsqueeze(0)}

    rows = [
        {"id": "en-0", "language": "en", "kind": "chat", "text": "long"},
        {"id": "en-1", "language": "en", "kind": "chat", "text": "short"},
        {"id": "en-2", "language": "en", "kind": "chat", "text": "short"},
        {"id": "ja-0", "language": "ja", "kind": "chat", "text": "short"},
        {"id": "ja-1", "language": "ja", "kind": "chat", "text": "short"},
    ]
    skipped = []
    chosen = selected_training_rows({"train": rows}, 4, Processor(), skipped)
    assert [row["id"] for row in chosen] == ["en-1", "ja-0", "en-2", "ja-1"]
    assert skipped == ["en-0"]


def test_projection_reader_reserves_four_training_rows(tmp_path) -> None:
    name = "test.projection"
    rows = []
    for index in range(8):
        filename = f"row-{index}.safetensors"
        path = tmp_path / filename
        save_file(
            {"input": torch.full((2, 128), float(index)), "output": torch.full((2, 1), float(index))},
            str(path),
        )
        rows.append({"projections": [{"module": name, "file": filename, "sha256": sha256_file(path)}]})
    manifest = {"targets": [name], "rows": rows, "held_row_count": 4}
    train_x, train_y, held_x, held_y = read_target_rows(tmp_path, manifest, 0, torch.device("cpu"))
    assert train_x.shape == (8, 128)
    assert held_x.shape == (8, 128)
    assert train_y[:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert held_y[:, 0].tolist() == [4, 4, 5, 5, 6, 6, 7, 7]
    manifest["held_row_count"] = 2
    train_x, _, selection_x, _, audit_x, _ = read_target_splits(tmp_path, manifest, 0, torch.device("cpu"), 2)
    assert train_x[:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert selection_x[:, 0].tolist() == [4, 4, 5, 5]
    assert audit_x[:, 0].tolist() == [6, 6, 7, 7]
    with pytest.raises(ValueError, match="invalid"):
        read_target_splits(tmp_path, manifest, 0, torch.device("cpu"), 6)
