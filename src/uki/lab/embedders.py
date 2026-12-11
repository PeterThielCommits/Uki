"""[LAB] Hugging Face sentence embedder for the hybrid RAG eval (implements `uki.rag.hybrid.Embedder`).

multilingual-e5-small (MIT, 118M parameters, XLM-R vocabulary with Kazakh): mean pooling over the last hidden state,
"query: " / "passage: " prefixes as its model card requires. Revision pinned; weights stay in the local HF cache.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModel, AutoTokenizer

from uki.lab.data import CACHE

E5_SMALL = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")


class HFEmbedder:
    def __init__(self, model_id: str = E5_SMALL[0], revision: str = E5_SMALL[1], batch: int = 32,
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
