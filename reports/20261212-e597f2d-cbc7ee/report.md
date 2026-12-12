# run_id=20261212-e597f2d-cbc7ee

[LAB] hybrid RAG on the M7 Belebele corpus: 976 passages, 1552 chunks, 3276 queries; embedders e5-base@d128750; RRF depth 50. Cells: R@5.

| arm | kk | kk_keyboard | kk_keyboard_ru | kk_latin | kk_translit | ru | ru_translit | p50 ms (CPU) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.859 | 0.863 | 0.840 | 0.819 | 0.808 | 0.925 | 0.905 | 1.675 |
| dense:e5-base | 0.787 | 0.464 | 0.500 | 0.669 | 0.432 | 0.976 | 0.956 | 147.262 |
| hybrid:e5-base | 0.880 | 0.812 | 0.812 | 0.831 | 0.783 | 0.976 | 0.963 | 6.936 |
| dense+r:e5-base | 0.787 | 0.732 | 0.770 | 0.757 | 0.747 | 0.976 | 0.956 | 4.567 |
| hybrid+r:e5-base | 0.880 | 0.863 | 0.882 | 0.863 | 0.857 | 0.976 | 0.963 | 7.212 |

Paired bootstrap, R@5 hybrid+r:e5-base − hybrid:e5-base [95%]:

- kk: +0.0000 [+0.0000; +0.0000]
- kk_keyboard: +0.0506 [+0.0253; +0.0781]
- kk_keyboard_ru: +0.0696 [+0.0422; +0.0992]
- kk_latin: +0.0316 [+0.0127; +0.0506]
- kk_translit: +0.0738 [+0.0443; +0.1034]
- ru: +0.0000 [+0.0000; +0.0000]
- ru_translit: +0.0000 [+0.0000; +0.0000]

e5-base: passage embedding 76.1 s on lab CPU; vectors 4.8 MB float32.