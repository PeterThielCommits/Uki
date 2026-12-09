"""TrainingExample (Appendix A.2): frozen, schema-validated on demand."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from uki.ingest.base import short_hash

Kind = Literal["style", "knowledge", "anchor", "replay"]
MsgRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Msg:
    role: MsgRole
    content: str
    train: bool


@dataclass(frozen=True)
class Example:
    kind: Kind
    lang: Literal["ru", "kk", "mixed"]
    messages: tuple[Msg, ...]
    source_ref: tuple[str, ...]
    quality: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({"pii_clean": True}))
    conversation: str = ""  # grouping key for the split (chat id / doc id); not serialized

    @property
    def id(self) -> str:
        body = "\x1e".join(f"{m.role}\x1f{m.content}" for m in self.messages)
        return "ex_" + short_hash(self.kind, body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "lang": self.lang,
            "messages": [{"role": m.role, "content": m.content, "train": m.train} for m in self.messages],
            "source_ref": list(self.source_ref),
            "quality": dict(self.quality),
        }

    def with_quality(self, **extra: Any) -> Example:
        return Example(self.kind, self.lang, self.messages, self.source_ref,
                       MappingProxyType({**self.quality, **extra}), self.conversation)  # fmt: skip
