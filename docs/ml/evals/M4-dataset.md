## EVAL: M4-dataset
Created: 2026-12-08

### Capability Evals
- [ ] C1 Стиль: цель = реплика пользователя (train=true), собеседники train=false, пересланное исключено
- [ ] C2 Знания: Q/A по документам с цитатой; ответ — подстрока/покрытие источника (groundedness лексическая ≥ θ)
- [ ] C3 Фильтры: язык, длина, точный и near-dup (MinHash) дедуп, PII-выходной шлюз — счётчики воронки в отчёте
- [ ] C4 Hold-out по беседе/документу и времени; ни один source_ref hold-out не встречается в train (тест)
- [ ] C5 Манифест: sha256 канонизированного JSONL; два прогона с одним сидом → один хэш
- [ ] C6 Cold-start: < N_min токенов → `E_DATA_INSUFFICIENT`
- [ ] C7 Все примеры валидны по schemas/training_example.v1.json

### Regression Evals
- [ ] R1 Детерминизм манифеста (pass^3)
- [ ] R2 Канарейки из PII-корпуса отсутствуют в train/hold-out после шлюза

### Success Criteria
- Все C; покрытие dataset/ ≥ 85%
