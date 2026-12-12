# run_id=20261212-c6b1b9b-483b0e

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 300 native Kazakh questions. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25_m7 | 0.763 / 0.880 | 0.800 / 0.930 | 0.726 / 0.810 | 0.763 / 0.873 | 5.158 |
| bm25 | 0.772 / 0.880 | 0.811 / 0.930 | 0.744 / 0.860 | 0.776 / 0.890 | 6.289 |
| dense | 0.919 / 0.970 | 0.770 / 0.900 | 0.387 / 0.470 | 0.692 / 0.780 | 99.026 |
| hybrid_m7 | 0.839 / 0.950 | 0.850 / 0.930 | 0.673 / 0.790 | 0.787 / 0.890 | 109.623 |
| hybrid | 0.850 / 0.980 | 0.848 / 0.930 | 0.677 / 0.780 | 0.792 / 0.897 | 110.854 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- bm25 - bm25_m7: +0.0127 [-0.0068; +0.0318]
- hybrid - hybrid_m7: +0.0046 [-0.0088; +0.0184]
- hybrid - bm25: +0.0160 [-0.0146; +0.0465]
- dense - bm25: -0.0836 [-0.1332; -0.0342]