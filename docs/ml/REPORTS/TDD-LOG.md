# TDD-лог (RED → GREEN), Этап 1

| Модуль | RED (тесты до кода) | GREEN | Коммит |
|---|---|---|---|
| core | `pytest tests` → `ModuleNotFoundError: uki.core.errors` (2 collection errors) | 71 passed, cov 84% | c892970 (RED) → 9328d4c |
| lang | `pytest tests/unit/test_lang.py` → collection error (нет `uki.lang`) | 15 passed | см. ниже |
| pii.validators + synth.numbers | `pytest tests/property/test_pii_validators.py` → collection error | 5 passed (1 200 hypothesis-примеров) | см. ниже |
| dataset.split (регрессия) | `pytest tests/unit/test_dataset.py tests/integration/test_lab_lora.py` → 4 FAILED (весь единственный чат уходил в hold-out: train = 0; пустой train не отклонялся) | все тесты зелёные; ключ `tg:{chat}:s{session}`; `E_DATA_INSUFFICIENT` при пустом train/hold-out | e64b2bf |
| review regressions (guard, probes, A/B, stats, split, masking, tz, cli, IBAN) | `pytest tests/unit/test_review_regressions.py` → 28 RED до исправлений; IBAN-пробел найден property-тестом | все зелёные; 323 passed, ruff/mypy чисто, покрытие 91% | см. `git log` |
| eval.exposure + lab.canary | `pytest tests/unit/test_exposure.py tests/integration/test_lab_lora.py` → ошибки импорта до кода | зелёные; позитивный контроль: ранг 1 из 65 после запоминания | см. `git log` |
| S2 U1 devices (profile, ladder, plan) | `pytest tests/unit/test_devices.py` → ошибка импорта (модулей нет) | 24 зелёных; golden-планы, монотонность (hypothesis) | 0f7ced1 |
| S2 U2 power + thermal | `pytest tests/unit/test_power_thermal.py` → ошибка импорта | зелёные; I-4 как property-тест | 0f7ced1 |
| S2 U3 checkpoint + chunk + chaos | `pytest tests/unit/test_checkpoint_chunk.py` → ошибка импорта; затем 50 FAILED (тест терял потери убитого чанка — ошибка теста, исправлена) | 50 сидов chaos бит-в-бит | 4d11ef1 |
| S2 U4 adapters + night | `pytest tests/unit/test_adapters_night.py` → ошибка импорта | зелёные | 582bfbe |
| S2 U5 parity | `pytest tests/unit/test_parity.py` → ошибка импорта | зелёные | 46d78de |
| S2 U6 companion | `pytest tests/unit/test_companion.py` → ошибка импорта | зелёные | 719613d |
| S2 U7 sim | `pytest tests/unit/test_night_sim.py` → ошибка импорта; затем 1 FAILED (ошибка в тесте: пороги Android) | зелёные | 164a629 |
| S2 review regressions | новые тесты атак (копия адаптера, дубликаты ключей, id-контрабанда, указатель, гистерезис, пересохранение) — падали/отсутствовали | 646 passed | e2a08ea… |
| S2 golden + gate2 + night mode | `pytest tests/unit/test_gate2.py` → ошибка сбора (нет `uki.eval.gate2`); golden-тесты до генератора | зелёные | 4198ae9 (отклонение: C30–C32 внесены в eval-файл после коммита) |
| S2 `uki bench` этапа 2 | `pytest tests/unit/test_review_regressions.py -k cli` → 2 FAILED (нет наборов, `--seed` передавался) | 3 passed | 985e17d |
| S2 ревью 4198ae9 (BLOCK) | `pytest tests/unit/test_gate2.py` → ошибка сбора (`Criteria` без новых полей); `test_devices.py` → 7 FAILED (deepcopy, строгий bool, `floor` 699839); `test_golden.py` → 1 FAILED (правила не записаны) | gate2 33, devices 36, golden 12, frozen 2 — зелёные | 1355791 |
| S2 security re-review 1355791 | `pytest tests/unit/test_gate2.py` → ошибка сбора (`min_planned_tokens`); `test_devices` 8 FAILED (строгие числа), `test_frozen` 1 FAILED (hash), `test_golden` 1 FAILED; `tests/integration/test_torch_backend.py` → 2 FAILED (глобальный RNG, lr) | gate2 50, всё 737 passed | 801cef3 (RED) → c4b6a20 |
| CLI `--` в `uki bench` | `pytest -k cli` → 1 FAILED (разделитель уходил в скрипт) | 4 passed | этот коммит |
