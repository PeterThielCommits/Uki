# TDD-лог (RED → GREEN), Этап 1

| Модуль | RED (тесты до кода) | GREEN | Коммит |
|---|---|---|---|
| core | `pytest tests` → `ModuleNotFoundError: uki.core.errors` (2 collection errors) | 71 passed, cov 84% | c892970 (RED) → 9328d4c |
| lang | `pytest tests/unit/test_lang.py` → collection error (нет `uki.lang`) | 15 passed | см. ниже |
| pii.validators + synth.numbers | `pytest tests/property/test_pii_validators.py` → collection error | 5 passed (1 200 hypothesis-примеров) | см. ниже |
| dataset.split (регрессия) | `pytest tests/unit/test_dataset.py tests/integration/test_lab_lora.py` → 4 FAILED (весь единственный чат уходил в hold-out: train = 0; пустой train не отклонялся) | все тесты зелёные; ключ `tg:{chat}:s{session}`; `E_DATA_INSUFFICIENT` при пустом train/hold-out | e64b2bf |
| review regressions (guard, probes, A/B, stats, split, masking, tz, cli, IBAN) | `pytest tests/unit/test_review_regressions.py` → 28 RED до исправлений; IBAN-пробел найден property-тестом | все зелёные; 323 passed, ruff/mypy чисто, покрытие 91% | см. `git log` |
| eval.exposure + lab.canary | `pytest tests/unit/test_exposure.py tests/integration/test_lab_lora.py` → ошибки импорта до кода | зелёные; позитивный контроль: ранг 1 из 65 после запоминания | см. `git log` |
