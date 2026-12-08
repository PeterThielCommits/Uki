"""Public eval data (lab-only, network allowed here; never shipped to devices)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from uki.lab.candidates import BELEBELE_REVISION

CACHE = Path(".cache/hf")


def belebele(lang: str) -> list[dict[str, Any]]:
    path = hf_hub_download(
        "facebook/belebele", f"data/{lang}.jsonl", repo_type="dataset", revision=BELEBELE_REVISION, cache_dir=CACHE
    )
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
