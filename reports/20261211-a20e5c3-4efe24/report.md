# run_id=20261211-a20e5c3-4efe24

- equal training: 165 examples × 40 steps × 2 seeds per arm; test 157 examples from held-out trees; test targets seen in training: {'clean': 0, 'unfiltered': 0, 'rejected': 0}
| arm | Δ test NLL [95% CI] | Δ general NLL [95% CI] | ru / kk | rel % |
|---|---|---|---|---|
| clean | -0.2814 [-0.3251; -0.2420] | -0.1323 [-0.1464; -0.1188] | -0.1628 / -0.1017 | -4.29 |
| unfiltered | -0.2946 [-0.3438; -0.2504] | -0.1300 [-0.1461; -0.1147] | -0.1650 / -0.0949 | -4.22 |
| rejected | -0.2919 [-0.3513; -0.2412] | -0.1238 [-0.1396; -0.1080] | -0.1598 / -0.0878 | -4.02 |
- clean_minus_unfiltered: +0.0132 [+0.0064; +0.0207], clean better on 64/157 test examples
- clean_minus_rejected: +0.0105 [-0.0050; +0.0289], clean better on 83/157 test examples