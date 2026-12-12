"""How generated answers END, shared by the real-export benches (ADR-0028/0030): stopped by the model, cut by the
token cap, broken off after a colon / dash, or going round in circles. Lengths alone mislead: an answer cut at the
cap looks "longer" than a finished one."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Generic questions for before/after samples: a channel post has no interlocutor turn to answer, and the owner's own
# topics must never enter the repository (they come from a prompts file outside it).
SAMPLE_PROMPTS = (
    "Кратко объясни идею проекта команде.", "Как мы будем привлекать новых участников?", "Что делает каждый в команде?",
    "Какие форматы встреч ты предлагаешь?", "Что включить в первую версию продукта?", "Напиши сообщение в чат команды о планах на завтра.",
    "Почему ты так решил?", "Как проверить, что программа работает?",
)  # fmt: skip


def looped(answer: str, times: int = 3) -> bool:
    """The same line (list numbering ignored) said ``times`` times or more: the answer is going round in circles."""
    lines = [re.sub(r"^\W*\d*[.)]?\s*", "", ln).strip().lower() for ln in answer.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 12]
    return any(lines.count(ln) >= times for ln in set(lines))


def answer_shape(answers: Sequence[str], n_tokens: Sequence[int], max_new: int) -> dict[str, float]:
    stripped = [a.strip() for a in answers]
    capped = [n >= max_new - 1 for n in n_tokens]
    done = [a for a, c in zip(stripped, capped, strict=True) if not c]
    return {"capped": sum(capped), "stopped": len(done),
            "broken_off": sum(a.endswith((":", ",", "—", "-")) or not a for a in done),
            "looped": sum(looped(a) for a in stripped),
            "mean_chars": sum(len(a) for a in stripped) / max(1, len(stripped)),
            "mean_chars_stopped": sum(len(a) for a in done) / max(1, len(done))}  # fmt: skip
