# run_id=20261212-8cdb410-f8d4a1

[LAB] hybrid RAG on the M7 Belebele corpus: 976 passages, 1552 chunks, 5400 queries; embedders e5-small@614241f, e5-base@d128750; RRF depth 50. Cells: R@5.

| arm | kk | kk_keyboard | kk_latin | kk_translit | ru | ru_translit | p50 ms (CPU) |
|---|---|---|---|---|---|---|---|
| bm25 | 0.852 | 0.844 | 0.818 | 0.809 | 0.921 | 0.894 | 1.456 |
| dense:e5-small | 0.744 | 0.387 | 0.552 | 0.363 | 0.941 | 0.916 | 26.668 |
| hybrid:e5-small | 0.884 | 0.806 | 0.798 | 0.763 | 0.969 | 0.952 | 6.669 |
| dense:e5-base | 0.790 | 0.467 | 0.666 | 0.443 | 0.954 | 0.931 | 148.294 |
| hybrid:e5-base | 0.880 | 0.813 | 0.826 | 0.792 | 0.972 | 0.958 | 6.701 |

Paired bootstrap, R@5 hybrid:e5-base − hybrid:e5-small [95%]:

- kk: -0.0044 [-0.0200; +0.0111]
- kk_keyboard: +0.0078 [-0.0144; +0.0300]
- kk_latin: +0.0278 [+0.0067; +0.0489]
- kk_translit: +0.0289 [+0.0067; +0.0500]
- ru: +0.0033 [-0.0044; +0.0111]
- ru_translit: +0.0056 [-0.0044; +0.0156]

PREREG H4 (lower bound ≥ -0.02 on every type): **True** (worst -0.0200); H5 (kk better): **False**

e5-small: passage embedding 35.4 s on lab CPU; vectors 2.4 MB float32.

e5-base: passage embedding 113.5 s on lab CPU; vectors 4.8 MB float32.