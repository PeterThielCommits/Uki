# run_id=20261212-cb61bb3-1fafc1

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 147 native Kazakh questions, typed `kk`. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25 | 0.820 / 0.896 | 0.827 / 0.935 | 0.692 / 0.792 | 0.776 / 0.871 | 6.875 |
| dense | 0.906 / 0.958 | 0.858 / 1.000 | 0.596 / 0.623 | 0.779 / 0.850 | 132.127 |
| hybrid | 0.872 / 0.958 | 0.908 / 0.978 | 0.735 / 0.830 | 0.834 / 0.918 | 90.368 |
| dense+r | 0.906 / 0.958 | 0.858 / 1.000 | 0.596 / 0.623 | 0.779 / 0.850 | 74.547 |
| hybrid+r | 0.872 / 0.958 | 0.908 / 0.978 | 0.735 / 0.830 | 0.834 / 0.918 | 87.593 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- hybrid - bm25: +0.0581 [+0.0181; +0.0990]
- dense - bm25: +0.0032 [-0.0539; +0.0598]
- hybrid+r - hybrid: +0.0000 [+0.0000; +0.0000]
- dense+r - dense: +0.0000 [+0.0000; +0.0000]
- hybrid+r - bm25: +0.0581 [+0.0181; +0.0990]