# run_id=20261212-bf4e826-75ce94

[LAB] hybrid RAG on the M7 Belebele corpus: 976 passages, 1552 chunks, 3024 queries; embedders e5-base@d128750; RRF depth 50. Cells: R@5.

| arm | kk | kk_keyboard | kk_keyboard_ru | kk_latin | kk_translit | ru | ru_translit | p50 ms (CPU) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.845 | 0.847 | 0.824 | 0.817 | 0.810 | 0.917 | 0.884 | 1.673 |
| dense:e5-base | 0.793 | 0.469 | 0.502 | 0.662 | 0.455 | 0.933 | 0.906 | 148.041 |
| hybrid:e5-base | 0.880 | 0.805 | 0.831 | 0.819 | 0.803 | 0.969 | 0.953 | 7.111 |
| dense+r:e5-base | 0.793 | 0.723 | 0.782 | 0.763 | 0.756 | 0.933 | 0.906 | 4.686 |
| hybrid+r:e5-base | 0.880 | 0.864 | 0.876 | 0.855 | 0.850 | 0.969 | 0.953 | 7.203 |

Paired bootstrap, R@5 hybrid+r:e5-base − hybrid:e5-base [95%]:

- kk: +0.0000 [+0.0000; +0.0000]
- kk_keyboard: +0.0587 [+0.0305; +0.0869]
- kk_keyboard_ru: +0.0446 [+0.0188; +0.0728]
- kk_latin: +0.0352 [+0.0141; +0.0563]
- kk_translit: +0.0469 [+0.0211; +0.0728]
- ru: +0.0000 [+0.0000; +0.0000]
- ru_translit: +0.0000 [+0.0000; +0.0000]

e5-base: passage embedding 80.2 s on lab CPU; vectors 4.8 MB float32.