# run_id=20261212-c6b1b9b-078c1d

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 300 native Kazakh questions. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25_m7 | 0.763 / 0.880 | 0.800 / 0.930 | 0.726 / 0.810 | 0.763 / 0.873 | 5.345 |
| bm25 | 0.772 / 0.880 | 0.811 / 0.930 | 0.744 / 0.860 | 0.776 / 0.890 | 6.342 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- bm25 - bm25_m7: +0.0127 [-0.0068; +0.0318]