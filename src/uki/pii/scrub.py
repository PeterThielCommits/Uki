"""PII policy application (matrix type x owner x action, configs/pii/policy.yaml defaults)."""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from uki.pii.detect import SECRET_TYPES, Span, canonical_name, detect_spans
from uki.pii.surrogates import surrogate_for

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
        found = original[span.start : span.end]  # "Андрея": key on the contact it names, one surrogate per contact
        return surrogate_for(_name_key(canonical_name(found, ctx.known_other_names) or found), ctx.salt,
                             ctx.known_other_names)  # fmt: skip
    return f"[{span.type.upper()}]"


def _name_key(name: str) -> str:
    """One surrogate per name however it was typed (soft hyphen, NBSP, ё/е)."""
    chars = (unicodedata.normalize("NFKC", c) for c in name if unicodedata.category(c) != "Cf")
    return " ".join("".join(chars).replace("ё", "е").replace("Ё", "Е").split())


def scrub(text: str, ctx: ScrubContext) -> ScrubResult:
    # every known name is detected, surrogate-named contacts too ("Тимур"): with the label policy they must become
    # [PERSON]; with the surrogate policy a free surrogate maps to itself (idempotent) and a contact's name never does
    spans = detect_spans(text, known_names=ctx.known_other_names)
    counts = Counter(t for s in spans for t in s.types)  # a merged span counts each secret type it holds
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
