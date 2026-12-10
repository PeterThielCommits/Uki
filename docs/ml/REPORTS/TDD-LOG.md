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
| S2 security review dc862bb (H1/H2/M1–M4, L3/L6) | `pytest tests/unit/test_soaklog.py` → 15 FAILED (ключ чужого устройства, точность, манифест), `test_gate2.py` → ошибка сбора (`campaign_id`) | soaklog 22, gate2 + pipeline зелёные | a1ae25e |
| S2 code-review (пауза бюджета на тёплом устройстве, калибровка при редких чтениях, смесь duty) | `pytest -k warm_device` → пауза на `fair`/`light` не снималась; sparse → бюджет 120 вместо 60; mixed duty → drop 0,426 | 799 passed, покрытие 96,25 % | 25905c8, a1ae25e |
| S2 хвосты ревью (перенос бюджета, критическая пауза, headroom в симе) | `pytest -k carried` → TypeError (нет параметра); critical → бюджет оставался 600 | 805+ passed | этот коммит |
| S2 остаточные риски: страж провала, осторожная первая серия | `pytest -k "dip_guard or cautious or 9_min"` на губернаторе из main → 3 FAILED | зелёные | c5dd24b |
| `governor_violation` | `pytest -k governors_own` → 1 FAILED | зелёный | 52edb95 |
| Хранилище бюджета | `pytest tests/unit/test_budgetstore.py` → ModuleNotFoundError | 14 passed | 10be7d1 |
| Страж батареи | `pytest -k battery` → TypeError (нет параметра `battery_temp_c`) | зелёные | e821ca8 |
| Ревью 46ab746 (3 HIGH, 7 MEDIUM) | `pytest tests/unit/test_governor_review2.py tests/unit/test_budgetstore_review2.py` → 18 FAILED | 851 passed | 2484109, 4ad6e7f, 286aeea |
| Окно осторожности: суммарное время | `pytest -k oscillating` на правиле «по отрезку» → 1 FAILED | зелёный, доля токенов 0,959 → 0,991 | 9cc7f85 |
| Повторное ревью 23f32d5 (M-a/M-b, LOW) | `pytest -k "hysteresis_hold or battery_pause_at_the_warm or final_budget or governor_table"` → 4 FAILED (два теста валидатора были тавтологией — исправлены) | 856 passed | af12cda |
| PII-детектор: секреты в адресе, метки, digit-run, IBAN, неподвижная точка | `pytest tests/unit/test_pii_secret_survives_merge.py tests/property/test_pii_property.py` → RED на старом детекторе (property-тест подтверждён через `git stash`) | зелёные | be715fd, 1e341b1 |
| RagIndex: утечка соединения | `pytest tests/unit/test_rag_resources.py` → FAILED (соединение не закрывалось при ошибке конструктора) | зелёные | dd51f35 |
| Record.ts / Telegram date / смещения блоков PDF | `pytest tests/unit/test_record_ts.py tests/unit/test_ingest_offsets.py` → FAILED (невалидный ts принимался; PDF с первой страницей из цифр → E_SCHEMA_INVALID) | зелёные | a52256f, 4fe1163 |
| Guard / ночное состояние / питание: нечисловые значения | `pytest tests/unit/test_guard_nonfinite.py tests/unit/test_night_state_validation.py tests/unit/test_power_thermal.py` → FAILED (NaN принимался как «в норме») | зелёные | 6df8f8d, b5c8d3c, d5df333 |
| AdapterStore / checkpoint / companion | `pytest tests/unit/test_adapters_tmp_cleanup.py tests/unit/test_checkpoint_hardening.py tests/unit/test_companion.py` → FAILED (`.tmp-*` не удалялись; указатель шёл по symlink; повторное сохранение шага терялось; Ctrl-C проглатывался) | зелёные | 1a3d71c, 323dc5a, 0470da4 |
| NIGHT_ABORT_REASONS и normalize | `pytest tests/unit/test_error_codes_schema.py tests/unit/test_normalize_classes.py` → ошибка сбора до кода | зелёные; классы символов совпадают на всех 0x110000 кодовых точках | 64bd11a, 2630ed0 |
| PII: контекст OTP, PIN/CVV, паспорт, секретные фразы | `pytest tests/unit/test_pii_otp_context.py tests/unit/test_pii_passport_phrases.py` → 13 + 11 FAILED (утечки) | зелёные | см. `git log` |
| PII: обфусцированный e-mail | `pytest tests/unit/test_pii_email_obfuscated.py` → 5 FAILED (адрес оставался в тексте) | зелёные | см. `git log` |
| Ревью 3: лицензии, provenance, якоря схем | `pytest tests/unit/test_license_audit*.py tests/unit/test_runio.py tests/unit/test_review3_anchors.py` → FAILED (`MIT and LGPL` = green, GPL-веса = yellow; переименование в `src/` = «чистый» прогон; `rec_…\n` проходил схему) | зелёные | bc78f22, 22d04f3 |
| Ревью 3: ingest / dataset / RAG | `pytest tests/unit/test_review3_{pdf,text,dataset,dedup,docx,rag_train}.py` → FAILED (обход max_chars через кэш PDF, мусор cp1251, 94 % в hold-out, утечка знаний train↔hold-out, потеря DOCX, квадратичный dedup) | зелёные; dedup n = 4000: 21,3 с → 0,26 с | 28c8e9d |
| Ревью 3: runtime / companion / devices | `pytest tests/unit/test_review3_{checkpoint,adapters,thermal,night,soaklog,companion,profile_sim}.py` → FAILED (откат возобновлял отвергнутый шаг; `apply` продвигал всё, кроме "rolled_back"; NaN выключал лимиты) | зелёные; golden без изменений | 2e3e376 |
| Ревью 3: eval / бенчмарки | `pytest tests/unit/test_review3_{probes,ab,gate2,guard,exposure,parity,fsutil,bench}.py` → FAILED (граница утечек ×6 оптимистичнее; неизмеренное = «прошло»; 1 респондент = PASS) | зелёные | 4269610 |
| Ревью 3: PII / логи / язык | `pytest tests/unit/test_review3_{pii_*,logscrub,lang,surrogate_collision}.py` → 89 FAILED из 140 до правки (41 негатив зелёные) | зелёные; M3 = базовой линии (`reports/20261209-b95fc27-cb6ef1`) | 67760ff, b95fc27 |
| Ревью 3: стыки модулей (схемы, суррогаты, accepted) | `pytest tests/unit/test_review3_seams.py` → 8 FAILED (`\Z` в JS — литерал Z; «Нуржан» не исключал «Нұржан»; чужая конфигурация наследовала accepted) | зелёные; M3 и Гейт 2 сухой прогон без изменений (`reports/20261209-252b6eb-*`) | 252b6eb |
| Ревью 4: остаточные риски (keep_pending, NaN-запас, REQUIRED_HASHES) | `pytest tests/unit/test_review4_residual.py` → 15 FAILED до правки | 15 passed | 9ea0a3d |
| Ревью 4: провенанс, m1_score, сессии стиля, DOCX sdt | `pytest tests/unit/test_review4_{provenance,m1_score,style_sessions,docx}.py` → FAILED до правки (git от cwd; константная ось; ключ беседы; строки/ячейки в `w:sdt`) | всё 1423 passed, покрытие 97,14% | 949f640…af04495 |
| Латиница: langid по морфологии, кавычки, code-switching (ADR-0017) | `pytest tests/unit/test_lang_latin_cues.py` → 7 FAILED (формальный kk-транслит → `other`, ru-транслит → `other`, `.""" Они` не делится, короткое kk-предложение в ru-тексте не `mixed`) | 21 passed; M2 test kk-translit 1,000, ru-translit 1,000 | 6254a86 (контроли) → 08561af |
| Ingest без extra `docs` | `pytest tests/unit/test_ingest_optional_extras.py` → FAILED (`import docx` при загрузке `dispatch`; найдено на Kaggle) | passed; PDF/DOCX без extra → `E_UNSUPPORTED` | 45e8445 |
| RAG: запросы на клавиатурном транслите | `pytest tests/unit/test_translit_informal.py` → ошибка сбора (нет `informal_latn_to_cyrl`), затем 1 FAILED (`shkola` не раскрывается в «школ») | 18 passed; M7 ru_translit R@5 0,894, kk_translit 0,798 | 0a95a45 (типы запросов) → 3647dfe |
| Тесты провенанса из архива | Kaggle: 2 FAILED вне git-checkout | пропуск вне checkout, в checkout passed | f381cb9 |
| PII латиницей (I-9) | `pytest tests/unit/test_pii_translit_numbers.py` → 11 FAILED (`parol:`, `kod:`, `rastau kody`, `pasport`, `sekretnaya fraza`, числа словами латиницей); M3 транслит до: password 0,000, otp 0,496 (`58bf4ab`) | 26 passed; M3 транслит 1,000 по всем типам, precision 1,0 | 58bf4ab → b256e99 → b8e27fd |
| W3 noise guard: оцениваемые пассажи, разбиение по пассажу | Kaggle `45e8445`: `ValueError: no scorable examples`; `pytest tests/unit/test_lab_passages.py` → ошибка сбора (нет `uki.lab.passages`); при сиде 42 null∩MC = 10 (ru) / 5 (kk) пассажей | 8 passed; на реальных Belebele+Qwen3: 12 + 60 пассажей на язык, 0 слишком длинных, пересечений 0 | 5b5fa69 |
| W3 noise guard: пассажи не общие между языками | ревью кода: ru/kk строки делят `link`; на реальных данных null∩оценка = 28 пассажей; `pytest test_lab_passages.py test_review3_bench.py` → 2 FAILED | null∩оценка 0, общий NLL ru∩kk 0; 26 passed | 9b3862e |
| Лаб-файн-тюн для 7 семейств (ADR-0018) | `pytest tests/unit/test_chat_families.py` → ошибка сбора (нет `uki.lab.families`); старые цели: Phi-4 64/128, Qwen3.5 96/150, башни Gemma/Ministral | 34 passed; кодировка = `tokenizer.encode(официальный шаблон)` для 7/7 семейств | 34236f1 |
