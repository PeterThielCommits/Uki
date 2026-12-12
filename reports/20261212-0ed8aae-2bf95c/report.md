# run_id=20261212-0ed8aae-2bf95c

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 147 native Kazakh questions, typed `kk_translit`. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25 | 0.744 / 0.833 | 0.770 / 0.870 | 0.634 / 0.792 | 0.712 / 0.830 | 8.38 |
| dense | 0.714 / 0.750 | 0.485 / 0.630 | 0.349 / 0.377 | 0.511 / 0.578 | 136.531 |
| hybrid | 0.796 / 0.875 | 0.739 / 0.848 | 0.571 / 0.679 | 0.697 / 0.796 | 93.322 |
| dense+r | 0.874 / 0.938 | 0.817 / 0.913 | 0.537 / 0.585 | 0.735 / 0.803 | 136.654 |
| hybrid+r | 0.834 / 0.875 | 0.864 / 0.935 | 0.689 / 0.792 | 0.791 / 0.864 | 90.134 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- hybrid - bm25: -0.0155 [-0.0684; +0.0371]
- dense - bm25: -0.2016 [-0.2794; -0.1258]
- hybrid+r - hybrid: +0.0940 [+0.0552; +0.1353]
- dense+r - dense: +0.2240 [+0.1669; +0.2843]
- hybrid+r - bm25: +0.0785 [+0.0331; +0.1243]