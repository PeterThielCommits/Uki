# run_id=20261211-f6ddc79-88694c

[SIMULATION] resilience policy vs fixed night: 30 nights × 200 seeds per scenario; hazard model and every parameter are [ASSUMPTION] (see script docstring). Not device evidence.

| scenario | arm | completed nights | thermal aborts | mornings < 40% battery | train steps |
|---|---|---|---|---|---|
| cool_room | baseline | 30.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 3600.0 ± 0.0 |
| cool_room | policy | 30.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 3600.0 ± 0.0 |
| hot_room_under_pillow | baseline | 13.5 ± 0.4 | 16.5 ± 0.4 | 0.0 ± 0.0 | 2907.5 ± 18.2 |
| hot_room_under_pillow | policy | 25.0 ± 0.1 | 4.8 ± 0.1 | 0.0 ± 0.0 | 3376.3 ± 11.2 |
| weak_charger | baseline | 30.0 ± 0.0 | 0.0 ± 0.0 | 30.0 ± 0.0 | 3600.0 ± 0.0 |
| weak_charger | policy | 30.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2550.0 ± 0.0 |
| flaky_charger | baseline | 15.1 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2610.3 ± 31.8 |
| flaky_charger | policy | 17.4 ± 0.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2226.5 ± 31.3 |
| short_os_window | baseline | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2700.0 ± 0.0 |
| short_os_window | policy | 26.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2700.0 ± 0.0 |