# Uki SDK v1 — контракт для мобильной команды

Одна точка входа: `Bridge.handle(request: str) -> str`. Запрос и ответ — JSON по схемам
[`schemas/sdk_request.v1.json`](../../schemas/sdk_request.v1.json) и
[`schemas/sdk_response.v1.json`](../../schemas/sdk_response.v1.json). Решение и границы — [ADR-0021](adr/0021-stage3-sdk-ahead-of-gates.md).

## Жизненный цикл

```mermaid
sequenceDiagram
    autonumber
    participant U as Пользователь
    participant A as Приложение (UI)
    participant B as Bridge (ядро Uki)
    participant N as Ночь (NightRunner)
    U->>A: выбирает экспорт Telegram, заметки
    A->>B: import {files: [{name, data_b64}]}
    B-->>A: счётчики: records, chunks_indexed, files_kept
    U->>A: «когда встреча с куратором?»
    A->>B: ask {query, k}
    B-->>A: hits — свои очищенные фрагменты
    Note over A,B: RAG работает сразу, без обучения
    A->>N: ночью, на зарядке: run_night(inbox = night_inbox())
    N-->>A: отчёт ночи (числа и коды)
    A->>B: purge_inbox(report, snapshot) — сырьё удаляется после полной ночи
    U->>A: «удалить всё»
    A->>B: forget {confirm: "forget-all"}
    B-->>A: removed
```

## Методы

| method | params | result |
|---|---|---|
| `import` | `files`: 1–64 объектов `{name, data_b64}` (`.json` экспорт Telegram, `.txt`, `.md`, `.pdf`, `.docx`) | `files`, `files_kept`, `records`, `records_dropped_secrets`, `chunks_indexed`, `chunks_skipped_secret`, `issues` (код → число), `chunks_embedded` (новые плотные векторы; 0 без эмбеддера) |
| `ask` | `query` 1–1024 символа, `k` 1–20 (по умолчанию 5) | `hits`: `[{record_id, text, score}]` |
| `status` | `{}` | `sdk`, `core`, `rag_chunks`, `inbox_files`, `last_night` (`night_id`, `mode`, `decision`, `scale`, `reason`, `adapter_in_service`) или `null`, `decoding` (`strategy`, `repetition_penalty`, `max_new_tokens`: как рантайм приложения декодирует ответ, ADR-0029), `retrieval` (`hybrid` / `bm25`), `dense_chunks` |
| `forget` | `{"confirm": "forget-all"}` — без подтверждения не выполняется | `removed` |
| `undo` | `{"confirm": "undo-last-night"}` — кнопка «отменить прошлую ночь» | `adapter_in_service` (`null` — базовая модель) |

Ответ всегда содержит `v` = 1 и `id` из запроса. Успех: `ok: true` и `result`; ошибка: `ok: false` и `error` — один из
закрытых кодов `E_*` (`uki.core.errors.ErrorCode`). Текста ошибки нет намеренно: показывайте пользователю свою
локализованную строку по коду.

## Пример

```json
{"v": 1, "id": "3", "method": "ask", "params": {"query": "kitaphana", "k": 2}}
```

```json
{"v": 1, "id": "3", "ok": true, "result": {"hits": [{"record_id": "rec_effdf9d954cf29b5", "score": 1.11e-06,
 "text": "Ертең таңертең кітапханаға барамын. Математикадан үй тапсырмасы: 12-есеп."}]}}
```

Запрос латиницей без казахских букв находит заметку на кириллице: поиск раскрывает транслит и сводит казахские буквы
к русской раскладке (ADR-0017).

## Гибридный поиск (ADR-0035)

Без эмбеддера `ask` — BM25. Чтобы включить гибрид BM25 + плотные векторы с восстановлением казахских букв
(ADR-0024, ADR-0034), приложение передаёт в `DeviceConfig(embedder=...)` объект с `dim` и
`embed(texts, kind) -> float32[len(texts), dim]`, где `kind` — `"query"` или `"passage"`, и `embedder_id` — модель и
ревизию (например, `"e5-base@d128750"`): без него SDK заметит только смену размерности. Порт обязан повторить
лабораторный эмбеддер (e5-base@d128750, префиксы `query: ` / `passage: `), иначе измеренные числа к нему не относятся.

- Векторы считаются при `import` и лежат в `dense.json` / `dense.f32` / `dense.model`; `forget` удаляет и их, и то, что
  выучено из текстов в памяти процесса.
- Индекс векторов на каждом импорте приводится к точному набору фрагментов: оборванный импорт, файлы, проиндексированные
  до появления эмбеддера, файлы векторов, разорванные падением, и смена эмбеддера догоняются следующим `import`.
- Пока векторы не совпадают с эмбеддером (нет индекса, другая размерность или `embedder_id`), `ask` отвечает через BM25, а
  `status.retrieval` = `"bm25"`.

## Что гарантирует ядро

- Сеть не открывается (I-1). Текст пользователя не попадает в логи (I-2) и в ошибки.
- В индекс не попадают фрагменты с секретами (пароли, коды, карты); имена контактов заменены суррогатами той же солью,
  что и в ночном обучении.
- Сырой файл лежит в `inbox/` под именем-хэшем только до первой полной ночи; файл, целиком состоящий из секретов, не
  сохраняется.
- `forget` удаляет только файлы SDK и не следует по символическим ссылкам.
- `undo` снимает с обслуживания последний принятый адаптер; его файлы живут до следующего продвижения, поэтому
  случайную отмену можно вернуть. Для `undo` приложение передаёт в `DeviceConfig` ключ хранилища адаптеров и `BaseSpec`.

## Порт на iOS/Android

1. Реализуйте `Bridge` на Swift/Kotlin или встройте эталон.
2. Прогоните [`tests/golden/sdk_bridge.json`](../../tests/golden/sdk_bridge.json): каждый `request` должен дать
   `expect` (числа с плавающей точкой — с относительной точностью 1e-9; BM25 считает SQLite FTS5).
3. Соль храните в Keychain/Keystore, в JSON её не передавайте.
4. Ночь запускайте только через `PowerPolicy` (зарядка, простой, батарея, место) — см. ADR-0009 и ADR-0019.

## Декодирование ответа (ADR-0029)

Ядро модель не запускает; ответ строит нативный рантайм приложения, и он обязан декодировать по правилу
`uki.runtime.decoding`: жадный выбор со штрафом за повтор. Для каждого различного id в контексте (подсказка +
сгенерированное) `score < 0 → score × penalty`, иначе `score / penalty`; следующий токен — наибольший, при равенстве —
меньший id; остановка перед токеном конца реплики. Параметры брать из `status.decoding`, не вшивать. Порт проверяется
по `tests/golden/decoding.json` (выбор и прогоны — точно, оценки — с относительной точностью 1e-6 во float32).
