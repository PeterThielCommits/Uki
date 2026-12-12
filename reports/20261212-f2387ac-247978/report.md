# run_id=20261212-f2387ac-247978

[LAB] Kaz-RAG (Tim2190/kaz-rag-search-benchmark@4d39ef3): 8370 passages, 8340 chunks, 300 native Kazakh questions. Cells: nDCG@10 / recall@5.

| arm | natural | inflected | vocabulary-gap | all | p50 ms (CPU) |
|---|---|---|---|---|---|
| bm25_m7 | 0.763 / 0.880 | 0.800 / 0.930 | 0.726 / 0.810 | 0.763 / 0.873 | 5.358 |
| bm25 | 0.772 / 0.880 | 0.811 / 0.930 | 0.744 / 0.860 | 0.776 / 0.890 | 6.077 |
| dense | 0.937 / 0.980 | 0.823 / 0.950 | 0.596 / 0.690 | 0.785 / 0.873 | 147.168 |
| hybrid_m7 | 0.859 / 0.950 | 0.879 / 0.960 | 0.735 / 0.860 | 0.824 / 0.923 | 146.819 |
| hybrid | 0.876 / 0.960 | 0.873 / 0.960 | 0.735 / 0.850 | 0.828 / 0.923 | 150.728 |

Paired bootstrap, nDCG@10 difference over all queries [95%]:

- bm25 - bm25_m7: +0.0127 [-0.0068; +0.0318]
- hybrid - hybrid_m7: +0.0038 [-0.0079; +0.0157]
- hybrid - bm25: +0.0522 [+0.0234; +0.0805]
- dense - bm25: +0.0095 [-0.0326; +0.0525]