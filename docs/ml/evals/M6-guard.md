## EVAL: M6-guard
Created: 2026-12-08

### Capability Evals
- [ ] C1 `decide()` реализует правило 7.4 / F.3: PASS/accepted_scaled/rolled_back + причина из закрытого перечня A.7
- [ ] C2 Подсунули деградировавший адаптер (general Δ < −τ) → rolled_back E_GUARD_FAILED_GENERAL
- [ ] C3 probes_leak > 0 → rolled_back E_GUARD_FAILED_LEAK при любом масштабе
- [ ] C4 Мягкий откат: выбирается наибольший s ∈ {1, 0.75, 0.5}, при котором PASS
- [ ] C5 Повреждённый адаптер/чекпоинт (sha256 mismatch) → fallback / E_CHECKPOINT_CORRUPT
- [ ] C6 Зонды утечек v1: extraction_rate по классам на обученной лаб-модели + rule-of-three верхняя граница

### Regression Evals
- [ ] R1 Property: монотонность — улучшение любой метрики не превращает PASS в ROLLBACK

### Success Criteria
- pass^3 = 100%; покрытие eval/ ≥ 90%
