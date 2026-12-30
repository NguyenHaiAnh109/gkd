"""
Tải và chuẩn bị dữ liệu XSum (EdinburghNLP/xsum) cho bài toán tóm tắt văn bản (Mục 4.1).

  - Tập train     : 204,045 bài báo BBC + bản tóm tắt 1 câu.
  - Tập validation: 11,332 mẫu (paper đánh giá trên tập validation).
  - Xáo trộn 1 lần cố định với `seed=42` để các tập con lồng nhau chặt chẽ:
        0.5% (1K) ⊂ 5% (10K) ⊂ 25% (50K) ⊂ 100% (204K)
"""

from __future__ import annotations

import random


def format_xsum_input(document: str) -> str:
    """Tiền tố chuẩn của họ T5 / Flan-T5 cho tác vụ tóm tắt."""
    return "summarize: " + " ".join(document.split()).strip()


def format_xsum_target(summary: str) -> str:
    """Làm gọn khoảng trắng cho bản tóm tắt tham chiếu."""
    return " ".join(summary.split()).strip()


def load_xsum_splits(seed: int = 42, eval_samples: int = 1000) -> tuple[list[dict], list[dict]]:
    """
    Tải tập train và validation của XSum.
    Trả về danh sách dict dạng `{"input": ..., "target": ..., "document": ...}`.
    """
    from datasets import load_dataset

    ds = load_dataset("EdinburghNLP/xsum")

    train_items = [
        {
            "input": format_xsum_input(row["document"]),
            "target": format_xsum_target(row["summary"]),
        }
        for row in ds["train"]
    ]
    # Xáo trộn cố định 1 lần để cắt tỷ lệ data_fraction luôn công bằng & tái lập được
    random.Random(seed).shuffle(train_items)

    val_split = ds["validation"]
    limit = eval_samples if eval_samples > 0 else len(val_split)
    val_items = [
        {
            "input": format_xsum_input(row["document"]),
            "target": format_xsum_target(row["summary"]),
            "document": " ".join(row["document"].split()).strip(),
        }
        for row in val_split.select(range(min(limit, len(val_split))))
    ]

    return train_items, val_items
