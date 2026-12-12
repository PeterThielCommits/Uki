"""Review 5: NFD document text is found; one dense slot per chunk id."""

import unicodedata

import numpy as np

from uki.rag.hybrid import DenseIndex
from uki.rag.index import kk_fold


# --- RAG: decomposed (NFD) document text is found; one dense slot per chunk id --------------------------------------
def test_kk_fold_composes_nfd_text() -> None:
    nfd = unicodedata.normalize("NFD", "Йогурт и ёлочные игрушки")
    assert kk_fold(nfd) == kk_fold("Йогурт и ёлочные игрушки")


def test_dense_index_dedupes_ids_within_one_batch() -> None:
    idx = DenseIndex(2).add(["a", "a", "b"], ["r", "r", "r"], np.array([[1, 0], [1, 0], [0, 1]], np.float32))
    assert idx.ids == ("a", "b") and idx.vectors is not None and idx.vectors.shape == (2, 2)
