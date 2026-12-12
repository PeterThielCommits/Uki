# run_id=20261212-dae3894-df3ded

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 147 native Kazakh questions, typed `kk_keyboard_ru`. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25 | 0.803 / 0.875 | 0.798 / 0.891 | 0.679 / 0.755 | 0.757 / 0.837 | 7.043 |
| dense | 0.767 / 0.875 | 0.545 / 0.609 | 0.269 / 0.264 | 0.518 / 0.571 | 139.655 |
| hybrid | 0.842 / 0.979 | 0.775 / 0.891 | 0.507 / 0.623 | 0.700 / 0.823 | 89.345 |
| dense+r | 0.913 / 0.958 | 0.838 / 0.978 | 0.577 / 0.585 | 0.768 / 0.830 | 139.051 |
| hybrid+r | 0.873 / 0.979 | 0.891 / 0.957 | 0.718 / 0.830 | 0.823 / 0.918 | 91.693 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- hybrid - bm25: -0.0564 [-0.1058; -0.0083]
- dense - bm25: -0.2390 [-0.3173; -0.1617]
- hybrid+r - hybrid: +0.1222 [+0.0796; +0.1672]
- dense+r - dense: +0.2507 [+0.1889; +0.3164]
- hybrid+r - bm25: +0.0658 [+0.0219; +0.1113]