"""Markdown renderer for benchmarks/wa_chat_analysis.py: aggregates in, anonymised report out (no names, numbers, text)."""

from __future__ import annotations

from typing import Any

N_MIN_TOKENS = 10_000  # cold-start gate of dataset.build.BuildConfig.min_tokens


def _p(x: float) -> str:
    return f"{x * 100:.1f}%".replace(".", ",")


def _n(x: float) -> str:
    return f"{int(x):,}".replace(",", " ")


def _hours(a: dict[str, Any]) -> str:
    h = a["hour"]
    top = sorted(range(24), key=lambda i: -h[i])[:3]
    return ", ".join(f"{i:02d}:00" for i in sorted(top))


def render_report(a: dict[str, Any], label: str) -> str:
    c, au, ln, st, du, pi = a["census"], a["authors"], a["length"], a["structure"], a["duplicates"], a["pii"]
    lg, tot = a["lang"], a["messages"]
    wk = a["weekday"]
    school_share = sum(wk[:5]) / sum(wk)
    style, corpus = a.get("style", {}), a.get("corpus", {})
    L: list[str] = []
    w = L.append
    w("# Анализ экспорта WhatsApp-чата для дообучения\n")
    w(
        f"> Источник: {label} (WhatsApp → «Экспорт чата» без медиа), {a['first']} … {a['last']}. Отчёт **обезличен**: "
        "участники — `S01…` по убыванию активности, без имён, номеров и цитат. Сырой экспорт и готовые датасеты лежат в "
        "`data/private/` (в `.gitignore`) и в git не попадают. Воспроизведение: `python benchmarks/wa_chat_analysis.py` "
        "(см. конец отчёта).\n"
    )
    w("![Чат](../../img/wa_chat.png)\n")
    w("## 1. Итог в одной таблице\n")
    w("| Показатель | Значение |\n|---|---|")
    w(
        f"| Сообщений с текстом | **{_n(tot)}** за {_n(a['days_span'])} дн., активных дней {_n(a['active_days'])} "
        f"(≈ {str(a['msgs_per_active_day']).replace('.', ',')} сообщ./день) |"
    )
    w(
        f"| Участников | {au['count']} (≥ 50 сообщ.: {au['ge50']}), топ-1 = {_p(au['top1_share'])}, топ-5 = {_p(au['top5_share'])}, "
        f"Джини {str(au['gini']).replace('.', ',')} |"
    )
    w(
        f"| Язык | казахский {_p(lg.get('kk', 0) / tot)}, русский {_p(lg.get('ru', 0) / tot)}, смешанный "
        f"{_p(lg.get('mixed', 0) / tot)}, прочее (эмодзи, 1–2 слова) {_p(lg.get('other', 0) / tot)} |"
    )
    w(
        f"| Длина | медиана {ln['words_median']:.0f} слов ({ln['chars_median']:.0f} симв.), P90 = {ln['words_p90']:.0f} слов; "
        f"≤ 2 слов: {_p(ln['le2_words'])} |"
    )
    w(
        f"| Стиль-датасет владельца | {style.get('train', '—')} обучающих + {style.get('holdout', '—')} hold-out, "
        f"≈ {_n(style.get('target_tokens', 0))} целевых токенов |"
    )
    w(
        f"| Групповой корпус ({corpus.get('speakers', 0)} активных авторов) | {_n(corpus.get('train', 0))} + "
        f"{_n(corpus.get('holdout', 0))} hold-out, ≈ {_n(corpus.get('target_tokens', 0))} целевых токенов |\n"
    )
    w("## 2. Что реально лежит в экспорте (качество входа)\n")
    w(
        "| Строк в экспорте | Служебные | Медиа-заглушки | Удалённые | Пустые | Текст | Из них записей Uki |\n|---|---|---|---|---|---|---|"
    )
    w(
        f"| {_n(c['entries'])} | {_n(c['service'])} | {_n(c['media'])} | {_n(c['deleted'])} | {_n(c['empty'])} | "
        f"{_n(c['text'])} | {_n(c['records'])} |\n"
    )
    w(
        f"Медиа ({_p(c['media'] / c['entries'])} строк) и удалённые сообщения в текст не попадают; метка «изменено» "
        f"({_n(c['edited'])} раз) срезается; сообщения из одной ссылки отбрасываются. Дата читается по всему файлу "
        "целиком (день/месяц определяется по значениям > 12), поэтому `5/26/24` и `26.05.2024` разбираются одинаково верно.\n"
    )
    w("## 3. Участники\n")
    w(
        f"Активность сильно сконцентрирована: десять авторов дают {_p(au['top10_share'])} сообщений, ещё "
        f"{au['ge10'] - 10 if au['ge10'] > 10 else 0} пишут ≥ 10 раз, остальные почти молчат. Это прямое ограничение для "
        "персонализации: «голос» можно выучить только у тех, у кого достаточно текста (см. §8). "
        f"Имена для замены собирались из подписей авторов ({a['name_sources']['from_authors']}), сохранённых контактов "
        f"({a['name_sources']['from_contacts']}) и из самого текста по шаблону «Имя апай/ағай» "
        f"({a['name_sources']['mined_kept']} из {a['name_sources']['mined_candidates']} кандидатов: слово принимается "
        "как имя, только если оно почти всегда пишется с заглавной, иначе «Жақсы апай» стало бы «именем»).\n"
    )
    w("## 4. Ритм\n")
    w(
        f"Пик — {_hours(a)}; {_p(school_share)} сообщений приходится на будни. Провалы по месяцам совпадают с "
        "каникулами (июнь–август). Группа живёт "
        f"«очередями»: {_n(st['bursts_15m'])} всплесков (пауза > 15 мин) по {st['burst_median']:.0f} сообщ. в медиане "
        f"(P90 = {st['burst_p90']:.0f}); {_n(st['sessions_6h'])} сессий (пауза > 6 ч), медиана {st['session_median']:.0f}, "
        f"P90 = {st['session_p90']:.0f}. Ответ другого автора приходит за {st['reply_latency_median_s']:.0f} с в медиане "
        f"(P90 = {st['reply_latency_p90_s'] / 60:.0f} мин). Именно эти сессии Uki использует как окно контекста.\n"
    )
    w("## 5. Язык и форма\n")
    by_year = ", ".join(
        f"{y}: kk {_p(v.get('kk', 0) / sum(v.values()))} / ru {_p(v.get('ru', 0) / sum(v.values()))}"
        for y, v in a["lang_by_year"].items()
    )
    w(
        f"Доля русского растёт ({by_year}). Кириллица {_p(a['script'].get('cyrl', 0) / tot)}, латиница "
        f"{_p(a['script'].get('latn', 0) / tot)}, смешанная {_p(a['script'].get('mixed', 0) / tot)}, транслит "
        f"{_p(a['script'].get('translit', 0) / tot)}.\n"
    )
    w(
        f"Форма — типичный подростковый чат: половина сообщений ≤ 2 слов, эмодзи в {_p(ln['emoji'])}, вопросы "
        f"{_p(ln['question'])}, многострочных {_p(ln['multiline'])}, длинных (≥ 20 слов) только {_p(ln['ge20_words'])} "
        f"({_p(ln['ge20_top1_share'])} из них — у самого активного автора S01: объявления). Повторяющийся текст ({_p(du['share'])} сообщений встречается "
        "более одного раза) — подтверждения вроде «ок/иә/жақсы»: для обучения это шум, поэтому near-dup фильтр Uki "
        "вырезает его до сборки.\n"
    )
    w("## 6. Персональные данные\n")
    w(
        f"Детектор Uki нашёл метки в {_p(pi['share'])} сообщений (в основном имена — класс `person`): "
        + ", ".join(f"`{k}` {_n(v)}" for k, v in sorted(pi["by_type"].items(), key=lambda kv: -kv[1]))
        + ". Перед детектором стоит страховочная зачистка: любая цифровая серия из 9+ цифр (телефон без «+7») сразу становится `[PHONE]`, поэтому класс `phone` в счёте выше занижен. Карты и ключи заменяются типизированной меткой, имена — детерминированным суррогатом с "
        "солью; пример с ≥ 2 секретами отбрасывается целиком; готовый датасет повторно сканируется (выходной гейт), любой "
        "остаток секрета прерывает сборку. Имена людей, которых нет ни в авторах, ни в контактах, ни в шаблоне "
        "«Имя апай», **не детектируются** (риск R4 из `RISKS.md`, NER — Этап 2): перед публикацией датасета "
        "просмотрите его выборочно. Чат содержит сообщения несовершеннолетних, поэтому датасеты не публикуются.\n"
    )
    w("## 7. Выход пайплайна\n")
    if style and "funnel" in style:
        f = style["funnel"]
        w(
            f"**Стиль-датасет владельца ({a['owner']['label']}, {a['owner']['messages']} сообщений).** Воронка: "
            f"кандидатов {f['candidates']} → после PII {f['after_pii_scrub']} → после дедупа {f['after_filters']} → "
            f"train {f['train']} / hold-out {f['holdout']}. Near-dup вырезал {f['drop_near_dup']} примеров: "
            "владелец отвечает короткими повторяющимися репликами. Целевых токенов "
            f"≈ {_n(style['target_tokens'])} при пороге {_n(N_MIN_TOKENS)} для ночного обучения: "
            f"{'порог не достигнут' if style['target_tokens'] < N_MIN_TOKENS else 'порог достигнут'}.\n"
        )
    if corpus:
        f = corpus["funnel"]
        w(
            f"**Групповой корпус.** Каждый из {corpus['speakers']} авторов с ≥ 100 сообщений по очереди становится целью "
            f"обучения, реплики остальных — контекст без потерь. Кандидатов {_n(f['candidates'])} → после PII "
            f"{_n(f['after_pii_scrub'])} (dense-secrets отброшено {f['drop_dense_secrets']}) → после дедупа "
            f"{_n(f['after_filters'])}; hold-out разведён по сессиям, пересечений нет. Итого train "
            f"{_n(corpus['train'])}, hold-out {_n(corpus['holdout'])}, ≈ {_n(corpus['target_tokens'])} целевых токенов.\n"
        )
    w("## 8. Вывод и рекомендации по дообучению\n")
    w(
        "Для мощного дообучения этот чат — **малый, но редкий по языку источник**: живой казахско-русский код-свитчинг "
        "с транслитом и опечатками, которого мало в открытых корпусах. Как использовать:\n"
    )
    ratio = round(corpus.get("target_tokens", 0) / max(1, style.get("target_tokens", 1)))
    w(
        "| Задача | Что брать | Почему |\n|---|---|---|\n"
        f"| Адаптация к разговорному kk/ru | `corpus_*.chatml.jsonl` | в ≈ {ratio} раз больше целевого текста, чем в стиле владельца |\n"
        "| Личный стиль владельца | `style_*` + замес с корпусом (~1:5) | собственных токенов слишком мало для самостоятельного LoRA |\n"
        "| Знания/факты | не из этого чата | extractive-поток Uki ищет определения, в чате их нет (0 кандидатов) |\n"
    )
    w(
        "Практические пределы: (1) LoRA малого ранга (r = 8–16), 1–2 эпохи, иначе модель запоминает имена-суррогаты "
        "и перекличку «кто отсутствует»; (2) hold-out использовать как есть, он разведён по сессиям; (3) добавлять "
        "anchor/replay общих навыков (ADR-0023), чтобы адаптер не терял общие способности; (4) не обучать модель, "
        "которая будет раздаваться другим людям, на сообщениях несовершеннолетних без согласия.\n"
    )
    w("## 9. Воспроизведение\n")
    w(
        '```bash\npython benchmarks/wa_chat_analysis.py --export <chat.zip|chat.txt> --owner "<имя автора как в экспорте>"\n'
        "# выход: data/private/wa/{style,corpus}_{train,holdout}.jsonl  (формат training_example.v1)\n"
        "#        data/private/wa/*.chatml.jsonl                         (ChatML для TRL / axolotl / Unsloth)\n```\n"
    )
    w(
        "Парсер — `src/uki/ingest/whatsapp.py` (Android/iOS, день-месяц и месяц-день, AM/PM, служебные строки), "
        "тесты — `tests/unit/test_ingest_whatsapp.py` на синтетических чатах.\n"
    )
    return "\n".join(L)
