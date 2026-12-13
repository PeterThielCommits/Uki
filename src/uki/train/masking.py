"""Tokenization with loss masks: only messages with train=True contribute to the loss (section 8.3).

The default template is ChatML without a reasoning scaffold (the format every earlier run used). Model families
whose own chat template differs (Gemma's `<|turn>`, Phi's `<|user|>`, Qwen's empty `<think>` block in non-thinking
mode) get their own ChatTemplate from uki.lab.families. Only the reply of a trainable turn and its end-of-turn marker
are trained; headers, scaffolds, BOS and preamble never are. `encode` is injected so the core stays framework-free.

An example marked `quality["open_end"]` (a piece of a longer message that the user went on writing) ends on its last
trained text WITHOUT an end-of-turn marker: training the marker there teaches the model to stop where the piece was
cut — after "Этапы:" — which shows up as short, broken-off answers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uki.dataset.types import Example
from uki.lang.tokprep import canonical_for_model

IGNORE = -100
Encode = Callable[[str], list[int]]


def canonical_encode(encode: Encode) -> Encode:
    """`encode` behind `uki.lang.tokprep.canonical_for_model`: mixed-script words and invisible characters no longer
    shatter into byte pieces. Use the same wrapper for training and for generation (train/serve parity)."""
    return lambda text: encode(canonical_for_model(text))


@dataclass(frozen=True)
class ChatTemplate:
    start: str = "<|im_start|>"
    end: str = "<|im_end|>"
    header_suffix: str = "\n"  # after the role name
    turn_sep: str = "\n"  # after an end-of-turn marker that is followed by another turn
    assistant_role: str = "assistant"  # Gemma calls it "model"
    bos: str = ""  # emitted once at the very start (Gemma's <bos>)
    preamble: str = ""  # fixed untrained text after BOS (Granite's empty system turn)
    think: str = ""  # untrained scaffold before an assistant reply (non-thinking mode of reasoning models)
    think_scope: Literal["last", "all"] = "last"  # Qwen3: only the final reply; SmolLM3/Granite: every reply
    opens: tuple[tuple[str, str], ...] = ()  # per-role header overrides (Mistral: user "[INST]", assistant "")
    closes: tuple[tuple[str, str], ...] = ()  # per-role end-of-turn overrides (Mistral: user "[/INST]")

    def header(self, role: str) -> str:
        own = dict(self.opens)
        if role in own:
            return own[role]
        name = self.assistant_role if role == "assistant" else role
        return f"{self.start}{name}{self.header_suffix}"

    def close(self, role: str) -> str:
        return dict(self.closes).get(role, self.end)

    def reply_head(self, role: str, *, last: bool) -> str:
        """Header plus, for an assistant reply in scope, the reasoning scaffold."""
        scaffold = role == "assistant" and self.think and (last or self.think_scope == "all")
        return self.header(role) + (self.think if scaffold else "")

    def prompt(self, user_text: str) -> str:
        """Generation prompt for one user turn, as the model's own template renders it."""
        return (f"{self.bos}{self.preamble}{self.header('user')}{user_text}{self.close('user')}{self.turn_sep}"
                f"{self.reply_head('assistant', last=True)}")  # fmt: skip


def encode_example(ex: Example, encode: Encode, tpl: ChatTemplate, max_len: int) -> tuple[list[int], list[int]] | None:
    prefix = encode(tpl.bos + tpl.preamble) if tpl.bos + tpl.preamble else []
    ids: list[int] = list(prefix)
    labels: list[int] = [IGNORE] * len(prefix)
    last = len(ex.messages) - 1
    open_end = bool(ex.quality.get("open_end"))
    for n, m in enumerate(ex.messages):
        head = encode(tpl.reply_head(m.role, last=n == last))
        end = "" if open_end and n == last else tpl.close(m.role)
        body = encode(m.content + end) if m.train else encode(m.content + end + tpl.turn_sep)
        sep = encode(tpl.turn_sep) if m.train and n < last and tpl.turn_sep else []  # keeps the template layout
        ids.extend(head + body + sep)
        labels.extend([IGNORE] * len(head) + (body if m.train else [IGNORE] * len(body)) + [IGNORE] * len(sep))
    final = ex.messages[-1]
    final_end = "" if open_end else tpl.close(final.role)
    last_turn = len(prefix) + len(encode(tpl.reply_head(final.role, last=True))) + len(encode(final.content + final_end))
    if last_turn > max_len:  # the target alone does not fit: cutting would train on a headless fragment
        return None
    if len(ids) > max_len:  # keep BOS/preamble and the tail: the target is always last
        keep = max_len - len(prefix)
        ids, labels = prefix + ids[-keep:], [IGNORE] * len(prefix) + labels[-keep:]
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
