"""Tokenization with loss masks: only messages with train=True contribute to the loss (section 8.3).

ChatML-style template (native to Qwen); the end-of-turn token is trained only for trainable turns.
`encode` is injected so the core stays free of any ML framework.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uki.dataset.types import Example

IGNORE = -100
Encode = Callable[[str], list[int]]


@dataclass(frozen=True)
class ChatTemplate:
    start: str = "<|im_start|>"
    end: str = "<|im_end|>"

    def header(self, role: str) -> str:
        return f"{self.start}{role}\n"


def encode_example(ex: Example, encode: Encode, tpl: ChatTemplate, max_len: int) -> tuple[list[int], list[int]] | None:
    ids: list[int] = []
    labels: list[int] = []
    for n, m in enumerate(ex.messages):
        head = encode(tpl.header(m.role))
        body = encode(m.content + tpl.end) if m.train else encode(m.content + tpl.end + "\n")
        sep = encode("\n") if m.train and n < len(ex.messages) - 1 else []  # untrained: keeps the ChatML layout
        ids.extend(head + body + sep)
        labels.extend([IGNORE] * len(head) + (body if m.train else [IGNORE] * len(body)) + [IGNORE] * len(sep))
    last_turn = len(encode(tpl.header(ex.messages[-1].role))) + len(encode(ex.messages[-1].content + tpl.end))
    if last_turn > max_len:  # the target alone does not fit: cutting would train on a headless fragment
        return None
    if len(ids) > max_len:  # keep the tail: the target is always last
        ids, labels = ids[-max_len:], labels[-max_len:]
    if all(y == IGNORE for y in labels):
        return None
    return ids, labels


def batch_pad(
    rows: Sequence[tuple[list[int], list[int]]], pad_id: int
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    width = max(len(r[0]) for r in rows)
    ids = [r[0] + [pad_id] * (width - len(r[0])) for r in rows]
    labels = [r[1] + [IGNORE] * (width - len(r[1])) for r in rows]
    mask = [[1] * len(r[0]) + [0] * (width - len(r[0])) for r in rows]
    return ids, labels, mask
