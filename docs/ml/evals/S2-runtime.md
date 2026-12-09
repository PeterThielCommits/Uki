## EVAL: S2-runtime (Этап 2, без устройств)
Created: 2026-12-09 · Порог успеха фиксирован до кода. Устройственные метрики (E1–E7, soak) здесь НЕ проверяются.

### U1 DeviceProfile + PlanSolver (5.2, 5.3)
- [x] C1 Профиль валидируется (pydantic, frozen); неизвестные поля → E_SCHEMA_INVALID
- [x] C2 Golden: фиксированные профили → фиксированные планы (режим, ступень, токены)
- [x] C3 Property: больше RAM-бюджета → ступень не меньше; больше tps → токенов не меньше
- [x] C4 Нет измерений (`train_tps=null`) → консервативный план (не train_local на непроверенной ступени)
- [x] C5 mem ровно на 0,85·budget — проходит; +1 байт — нет
- [x] C6 Fallback: компаньон есть → companion; нет → rag_skills_only

### U2 PowerPolicy + ThermalGovernor (I-4, 8.7, F.1)
- [x] C7 PowerPolicy: каждое нарушение → свой код A.7; проверяется перед каждым чанком
- [x] C8 Губернатор: duty по состояниям iOS/Android из конфига; critical → чекпоинт + пауза до nominal
- [x] C9 Гистерезис: охлаждение не повышает duty раньше upshift_after_s
- [x] C10 Превентивное снижение по headroom (Android)
- [x] C11 ≥ N serious-событий за ночь → флаг replan

### U3 Checkpoint + chunk runner (8.6, F.2)
- [x] C12 Атомарная запись: tmp → fsync → rename; манифест sha256; хранится 2 + last_accepted
- [x] C13 Повреждённый последний → fallback на предыдущий; все повреждены → E_CHECKPOINT_CORRUPT
- [x] C14 Несовпадение хэшей base/tokenizer/dataset/config → отказ resume
- [x] C15 Chaos-resume (CPU, numpy-эталон): kill в случайный шаг ×50 → кривая потерь бит-в-бит
- [~] C16 (16 записанных прогонов бит-в-бит + 1 ранний, незаписанный, Δ=1,3e-5 > допуска 1e-6: 16/17 — не PASS по фиксированному допуску) Chaos-resume на реальной LoRA (Qwen3-0.6B, CPU): потери совпадают с непрерванной в допуске 1e-6 [lab, slow]

### U4 Adapter store + Night state machine (5.5, A.4, 8.8, I-8)
- [x] C17 Заголовок несовместим → E_ADAPTER_INCOMPATIBLE; подделка HMAC → отказ
- [x] C18 Деградировавший адаптер → указатель остаётся на last_accepted (I-8)
- [x] C19 Машина ночи: kill после любого состояния → resume с последнего завершённого
- [x] C20 Бюджет окна: guard не урезается; train урезается
- [x] C21 NightReport валиден по схеме; abort_reason ∈ A.7; текстов нет (canary-тест)

### U5 Parity (5.4)
- [x] C22 KL/top-1 считаются корректно (golden на ручных распределениях)
- [x] C23 (прокси на CPU; не паритет с телефоном) [MEASURED] прокси-паритет fp32 vs bf16 (и int8 dynamic) на Qwen3-0.6B, 200 промптов

### U6 LAN-компаньон (5.7) — security-reviewer обязателен
- [x] C24 Адрес не RFC1918/link-local/ULA → отказ; loopback/публичные → отказ
- [x] C25 Спаривание одноразовым кодом: неверный код → отказ; повтор кода → отказ; ≤ 5 попыток
- [x] C26 Порядок протокола PAIR→OFFER→UPLOAD→TRAIN→RETURN→WIPE строгий; лимиты размера
- [x] C27 UPLOAD принимает только PII-очищенный TrainSet (флаг + повторный скан); сырые записи → отказ
- [x] C28 WIPE удаляет рабочий каталог (тест), в т.ч. при ошибке/тайм-ауте

### U7 Симуляция ночи + бюджеты
- [x] C29 [SIMULATION] RC-тепловая модель + губернатор: время ночи и throughput — только как чувствительность к параметрам, не как результат Гейта 2

### U8 Порт на устройства, анализатор Гейта 2, ночной режим (C30–C32 записаны в eval-файл после коммита 4198ae9 — отклонение от 3.1, см. TDD-LOG; C33 — до кода)
- [x] C30 Golden-векторы для Swift/Kotlin: 9 файлов `tests/golden/*.json`, эталон воспроизводит их бит-в-бит; набор полный и покрывает ветки (`tests/unit/test_golden.py`)
- [x] C31 Анализатор Гейта 2 (`uki.eval.gate2`): без логов → FAIL `not_measured`; синтетика не считается; при `status: proposal` вердикт никогда не PASS; < 3 ночей → не PASS; X считается по непрерывным интервалам, а не по сумме (`tests/unit/test_gate2.py`)
- [x] C32 GO-NIGHT-MODE: `execution = background` только при измеренном `background_gpu = true`; симулированный профиль не может это заявить (`tests/unit/test_devices.py`)
- [x] C33 `uki bench` (I-5) запускает `s2-night-sim` и `gate2-analyze` в наборе `all`; тяжёлые `s2-parity`, `s2-chaos` — явно (`tests/unit/test_review_regressions.py -k cli`)

### U9 Функции снижения рисков R20/R23 (тесты-определения написаны до кода, строки eval — после, см. TDD-LOG)
- [x] C34 Одно определение «горячей серии» для анализатора и губернатора; онлайн ≤ офлайн (hypothesis) — `tests/unit/test_hotrun.py`
- [x] C35 Губернатор не обучает, когда серия ≥ бюджета (hypothesis, 200 трасс); бюджет самокалибруется `budget × target / R` (≤ ×2, пол) — `tests/unit/test_governor_budget.py`
- [x] C36 [SIMULATION] серия ≤ X = 10 мин на сетке нагрев ≤ 2 °C/мин, τ ≤ 120 мин — там же; отчёт `20261209-bc4cd10-2d8bc7`
- [x] C37 Подписанные логи: любая правка/удаление/вставка/смена `synthetic`/итога/ключа → проверка не проходит; ключ не в `repr`; `require_signed` без умолчания; golden воспроизводим без кода uki — `tests/unit/test_soaklog.py`, `test_gate2.py`, `test_golden.py`
- [x] C38 Сквозной сухой прогон: симуляция → подписанный лог → анализатор; правка после подписи обнаружена; Y в токенах на секунду вычислений — `tests/integration/test_soak_pipeline.py`, `uki bench --suite s2-soak-dryrun`

### Success Criteria
- Все C1–C38 pass^3; покрытие новых пакетов ≥ 90%, проект ≥ 80%
- Гейт 2 по этим evals НЕ может быть PASS (нет устройств) — фиксируется заранее
