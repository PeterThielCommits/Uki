## EVAL: core-scaffold
Created: 2026-12-08

### Capability Evals
- [ ] C1 `make verify` запускает ruff + mypy + pytest с `--cov-fail-under=80` одной командой
- [ ] C2 `uki.core.logging_scrub`: ни одна canary-строка из тестового корпуса не попадает в отформатированную запись лога (100% из N≥50 canary)
- [ ] C3 `run_id` имеет формат `YYYYMMDD-<sha7>-<cfg6>` и детерминирован для одного конфига
- [ ] C4 `seed_everything(42)` → идентичные последовательности `random`/`numpy` (и `torch`, если установлен)
- [ ] C5 Статическая проверка I-1: в `src/uki` нет импортов сетевых модулей (socket, http, urllib, requests, httpx, aiohttp, huggingface_hub)

### Regression Evals
- [ ] R1 Все frozen-типы неизменяемы (присваивание → исключение)
- [ ] R2 `UkiError` не включает пользовательский текст в `str()`

### Success Criteria
- pass^3 = 100% (детерминированные тесты)
