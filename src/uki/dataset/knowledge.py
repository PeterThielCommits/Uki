"""Knowledge stream (deterministic extractive baseline).

Definition-style list items `- **term** — definition.` and `Term — definition.` sentences become
standalone Q/A pairs with a verbatim answer from the source. The LLM-based generator (on-device,
per TZ) is a W2/W3 addition and must pass the same groundedness gate (`grounded >= 0.8`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from uki.core.types import Record
from uki.dataset.types import Example, Msg

_DEF = re.compile(r"^(?:[-*•]\s+)?(?:\*\*)?([^\n*—:]{2,60}?)(?:\*\*)?\s+[—-]\s+(.{8,400}?)\.?$")
_Q = {
    "ru": ("Что такое {t}?", "Дай определение: {t}.", "Объясни своими словами, что такое {t}."),
    "kk": ("{t} дегеніміз не?", "{t} ұғымына анықтама бер.", "{t} деген не, өз сөзіңмен түсіндір."),
}


def grounded_score(answer: str, source: str) -> float:
    words = [w for w in re.findall(r"\w+", answer.lower()) if len(w) > 2]
    if not words:
        return 0.0
    src = set(re.findall(r"\w+", source.lower()))
    return sum(w in src for w in words) / len(words)


def extract_knowledge(records: Sequence[Record]) -> list[Example]:
    out: list[Example] = []
    for rec in records:
        if rec.source.type not in ("md", "txt", "docx", "pdf", "note"):
            continue
        lang: Literal["ru", "kk"] = "kk" if rec.lang.primary == "kk" else "ru"
        for n, line in enumerate(ln for ln in rec.text.split("\n") if ln.strip()):
            m = _DEF.match(line.strip())
            if not m:
                continue
            term, definition = m.group(1).strip(), m.group(2).strip().rstrip(".")
            answer = f"{term} — {definition}."
            q = _Q[lang][n % 3].format(t=term)
            score = grounded_score(answer, rec.text)
            out.append(
                Example(
                    "knowledge",
                    lang,
                    (Msg("user", q, False), Msg("assistant", answer, True)),
                    (rec.id,),
                    conversation=f"doc:{rec.source.uri_hash}",  # parts of one document stay together
                ).with_quality(grounded=round(score, 3))  # fmt: skip
            )
    return out
