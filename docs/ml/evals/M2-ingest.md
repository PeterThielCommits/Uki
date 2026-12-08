## EVAL: M2-ingest
Created: 2026-12-08

### Capability Evals
- [ ] C1 Telegram result.json: text как строка и как массив сущностей; forwarded → is_forwarded; service/sticker отброшены; author.role по явному owner_id (без owner_id → ImportIssue, не угадываем)
- [ ] C2 TXT/MD: структура (заголовки, списки) сохраняется в `structure`
- [ ] C3 PDF (pypdf) и DOCX (python-docx): текст + заголовки; битый файл → ImportIssue, пакет продолжается
- [ ] C4 Идемпотентность: повторный импорт → те же `id`, 0 новых записей
- [ ] C5 Лимиты: файл > лимита размера, zip-bomb (DOCX), path traversal не роняют процесс
- [ ] C6 Все записи валидны по schemas/record.v1.json
- [ ] C7 Langid на сегментах ru / kk-Cyrl / kk-Latn / mixed: accuracy на размеченном наборе (отчёт, без порога на Этапе 1)

### Regression Evals
- [ ] R1 Golden: 0 потерянных символов (включая ә ғ қ ң ө ұ ү һ і) на golden-экспортах
- [ ] R2 Property: парсер никогда не бросает необработанное исключение на произвольных байтах (hypothesis, ≥200 примеров)

### Success Criteria
- Покрытие ingest/ и lang/ ≥ 90%; pass^3 = 100% регрессий
