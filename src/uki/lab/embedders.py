"""[LAB] Hugging Face sentence embedder for the hybrid RAG eval (implements `uki.rag.hybrid.Embedder`).

Default multilingual-e5-base (ADR-0032; MIT, 278M parameters, dim 768), multilingual-e5-small kept for comparison
(ADR-0024; MIT, 118M, dim 384). Both use the XLM-R vocabulary, which covers Kazakh: mean pooling over the last
hidden state, "query: " / "passage: " prefixes as their model cards require. Revisions pinned in
`uki.lab.candidates.EMBEDDERS`; weights stay in the local HF cache.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModel, AutoTokenizer

from uki.lab.candidates import DEFAULT_EMBEDDER, EMBEDDERS
from uki.lab.data import CACHE

E5_SMALL = EMBEDDERS["e5-small"]
E5_BASE = EMBEDDERS["e5-base"]
DEFAULT = EMBEDDERS[DEFAULT_EMBEDDER]

__all__ = ["DEFAULT", "DEFAULT_EMBEDDER", "E5_BASE", "E5_SMALL", "EMBEDDERS", "CachedQueries", "HFEmbedder"]


class HFEmbedder:
    def __init__(self, model_id: str = DEFAULT[0], revision: str = DEFAULT[1], batch: int = 32,
                 max_len: int = 256) -> None:  # fmt: skip
        self.tok: Any = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=CACHE)
        self.model: Any = AutoModel.from_pretrained(model_id, revision=revision, cache_dir=CACHE).eval()
        self.dim = int(self.model.config.hidden_size)
        self.batch, self.max_len = batch, max_len

    def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
        prefix = "query: " if kind == "query" else "passage: "
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch):
                enc = self.tok([prefix + t for t in texts[i : i + self.batch]], padding=True, truncation=True,
                               max_length=self.max_len, return_tensors="pt")  # fmt: skip
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                out.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)


class CachedQueries:
    """Wraps an embedder so that a query embedded by the dense arm is reused by the hybrid arm (bench speed only)."""

    def __init__(self, inner: HFEmbedder) -> None:
        self.inner, self.dim = inner, inner.dim
        self._cache: dict[str, npt.NDArray[np.float32]] = {}

    def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
        if kind != "query":
            return self.inner.embed(texts, kind)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for t, v in zip(missing, self.inner.embed(missing, "query"), strict=True):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, self.dim), np.float32)
