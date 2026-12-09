# run_id=20261209-f9d7817-de6981

[SIMULATION] synthetic signed logs, shipped criteria (status: proposal => never PASS). Not device data.

### governor: budget (ADR-0014) — gate PROVISIONAL

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 40 | 5.0 |
| d2-iphone-older | PROVISIONAL | — | 183 / 210 / 234 | 6.5 |
| d3-android-flagship | PROVISIONAL | battery_temp | 36 / 44 / 44 | 5.0 |
| d4-android-mid-kz | PROVISIONAL | battery_temp | 272 / 300 / 343 | 6.0 |

### governor: no budget — gate PROVISIONAL

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 38 | 9.0 |
| d2-iphone-older | PROVISIONAL | overheat_consecutive | 188 / 190 / 231 | 60.5 |
| d3-android-flagship | PROVISIONAL | battery_temp, overheat_consecutive | 36 / 40 / 44 | 13.5 |
| d4-android-mid-kz | PROVISIONAL | battery_temp, overheat_consecutive | 256 / 299 / 355 | 61.5 |

Tamper check (one sample's thermal state edited after signing): detected = True