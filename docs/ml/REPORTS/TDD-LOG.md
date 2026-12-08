# TDD-лог (RED → GREEN), Этап 1

| Модуль | RED (тесты до кода) | GREEN | Коммит |
|---|---|---|---|
| core | `pytest tests` → `ModuleNotFoundError: uki.core.errors` (2 collection errors) | 71 passed, cov 84% | c892970 (RED) → 9328d4c |
| lang | `pytest tests/unit/test_lang.py` → collection error (нет `uki.lang`) | 15 passed | см. ниже |
| pii.validators + synth.numbers | `pytest tests/property/test_pii_validators.py` → collection error | 5 passed (1 200 hypothesis-примеров) | см. ниже |
| dataset.split (регрессия) | `pytest tests/unit/test_dataset.py tests/integration/test_lab_lora.py` → 4 FAILED (весь единственный чат уходил в hold-out: train = 0; пустой train не отклонялся) | все тесты зелёные; ключ `tg:{chat}:s{session}`; `E_DATA_INSUFFICIENT` при пустом train/hold-out | e64b2bf |
