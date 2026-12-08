"""Dataset manifest: sha256 of canonical JSONL (sorted, UTF-8, NFC)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Sequence

from uki.dataset.types import Example


def canonical_jsonl(examples: Sequence[Example]) -> str:
    lines = sorted(
        unicodedata.normalize("NFC", json.dumps(e.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        for e in examples
    )
    return "\n".join(lines) + "\n"


def manifest_hash(examples: Sequence[Example]) -> str:
    return hashlib.sha256(canonical_jsonl(examples).encode("utf-8")).hexdigest()
