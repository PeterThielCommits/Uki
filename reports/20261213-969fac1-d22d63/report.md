# run_id=20261213-969fac1-d22d63

- equal training: 396 examples × 40 steps × 2 seeds per arm; test 160 examples from held-out trees; test targets seen in training: {'clean': 0, 'unfiltered': 0, 'rejected': 0}
| arm | Δ test NLL [95% CI] | Δ general NLL [95% CI] | ru / kk | rel % |
|---|---|---|---|---|
| clean | -0.2428 [-0.2756; -0.2137] | -0.1312 [-0.1462; -0.1172] | -0.1612 / -0.1013 | -4.26 |
| unfiltered | -0.2426 [-0.2725; -0.2153] | -0.1332 [-0.1478; -0.1195] | -0.1653 / -0.1012 | -4.32 |
| rejected | -0.2418 [-0.2781; -0.2103] | -0.1360 [-0.1514; -0.1210] | -0.1680 / -0.1039 | -4.41 |
- clean_minus_unfiltered: -0.0001 [-0.0046; +0.0038], clean better on 72/160 test examples
- clean_minus_rejected: -0.0010 [-0.0059; +0.0044], clean better on 98/160 test examples