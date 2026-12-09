"""PII policy application (matrix type x owner x action, configs/pii/policy.yaml defaults)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from uki.pii.detect import SECRET_TYPES, Span, detect_spans
from uki.pii.surrogates import SURROGATE_SET, surrogate_for

NamePolicy = Literal["surrogate", "label"]


@dataclass(frozen=True)
class ScrubContext:
    author_role: Literal["user", "other", "unknown"]
    known_other_names: tuple[str, ...] = ()
    names_policy: NamePolicy = "surrogate"
    drop_if_secrets_at_least: int = 2
    salt: bytes = field(kw_only=True)  # required: device-local random salt (Keychain/Keystore); never a default


@dataclass(frozen=True)
class ScrubResult:
    text: str
    counts: MappingProxyType[str, int] = field(default_factory=lambda: MappingProxyType({}))
    dropped: bool = False


def _replacement(span: Span, original: str, ctx: ScrubContext) -> str:
    if span.type == "person":
        if ctx.names_policy == "label":
            return "[PERSON]"
        return surrogate_for(original[span.start : span.end], ctx.salt)
    return f"[{span.type.upper()}]"


def scrub(text: str, ctx: ScrubContext) -> ScrubResult:
    names = tuple(n for n in ctx.known_other_names if n not in SURROGATE_SET)
    spans = detect_spans(text, known_names=names)
    counts = Counter(s.type for s in spans)
    out: list[str] = []
    pos = 0
    for s in spans:
        out.append(text[pos : s.start])
        out.append(_replacement(s, text, ctx))
        pos = s.end
    out.append(text[pos:])
    n_secrets = sum(v for k, v in counts.items() if k in SECRET_TYPES)
    return ScrubResult(
        text="".join(out), counts=MappingProxyType(dict(counts)), dropped=n_secrets >= ctx.drop_if_secrets_at_least
    )
