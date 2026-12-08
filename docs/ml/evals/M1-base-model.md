## EVAL: M1-base-model
Created: 2026-12-08 · PREREG: docs/ml/REPORTS/M1/PREREG.md

### Capability Evals
- [ ] C1 Токенизация: fertility (токенов/слово) и байт/токен на ru, kk-Cyrl, kk-Latn (детерм. транслит), mixed — для каждого кандидата на одном и том же корпусе (Belebele passages, n≥200 на язык)
- [ ] C2 Качество: Belebele rus_Cyrl / kaz_Cyrl accuracy через ранжирование log-prob вариантов (без генерации), один шаблон для всех, n≥100 на язык, 95% ДИ Уилсона
- [ ] C3 Память: размер весов при 4-бит (расчёт `params × 0.5625 Б` для q4 group64) + фактический размер bf16-файлов
- [ ] C4 Лицензия каждого кандидата подтверждена первоисточником (SOURCES.md)
- [ ] C5 Скоринг Приложения G + анализ чувствительности (±50% весов × 1000) → устойчивость ранга
- [ ] C6 Рекомендация по тирам T3/T2/T1/T0 + ADR

### Regression Evals
- [ ] R1 Повторный запуск `uki bench --suite base-select --seed 42` даёт идентичные fertility-числа (детерминизм)

### Success Criteria
- Все C выполнены с [MEASURED] или явно помечены [HYPOTHESIS] с причиной (нет GPU/устройств)
