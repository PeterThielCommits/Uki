# run_id=20261211-c694948-b8dda4

[LAB] hybrid RAG on the M7 Belebele corpus: 976 passages, 1552 chunks, 5400 queries; embedder intfloat/multilingual-e5-small@614241f (dim 384); RRF depth 50.

| arm | kk R@5 [95% Wilson] | kk_keyboard R@5 [95% Wilson] | kk_latin R@5 [95% Wilson] | kk_translit R@5 [95% Wilson] | ru R@5 [95% Wilson] | ru_translit R@5 [95% Wilson] | p50 ms (CPU) |
|---|---|---|---|---|---|---|---|
| bm25 | 0.836 [0.810; 0.858] | 0.838 [0.812; 0.860] | 0.810 [0.783; 0.834] | 0.798 [0.770; 0.823] | 0.921 [0.902; 0.937] | 0.894 [0.873; 0.913] | 0.801 |
| dense | 0.744 [0.715; 0.772] | 0.387 [0.355; 0.419] | 0.552 [0.520; 0.584] | 0.363 [0.333; 0.395] | 0.941 [0.924; 0.955] | 0.916 [0.896; 0.932] | 1119.844 |
| hybrid | 0.890 [0.868; 0.909] | 0.806 [0.778; 0.830] | 0.810 [0.783; 0.834] | 0.763 [0.735; 0.790] | 0.969 [0.955; 0.978] | 0.952 [0.936; 0.964] | 960.129 |

Passage embedding 193.7 s on lab CPU; vectors 2.4 MB float32.