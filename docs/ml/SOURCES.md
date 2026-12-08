# Проверенные внешние факты (Evidence Hygiene, раздел 2.1)

Формат: ID · факт · первоисточник (URL) · дата проверки · чем подтверждено.
Метод «HF API» = `curl https://huggingface.co/api/models/<id>` (поля `sha`, `gated`, `cardData.license`).

| ID | Факт | Источник | Проверено | Чем |
|---|---|---|---|---|
| S-01 | Qwen3-0.6B / 1.7B / 4B: лицензия apache-2.0, не gated; ревизии `c1899de`, `70d244c`, `1cfa9a7` | https://huggingface.co/Qwen/Qwen3-0.6B (и -1.7B, -4B) | 2026-12-08 | HF API |
| S-02 | Qwen3.5-0.8B / 2B / 4B (релиз 2026-02): apache-2.0, файл LICENSE = Apache 2.0; модель мультимодальная (`image-text-to-text`, `qwen3_5`); ревизии `2fc0636`, `15852e8`, `851bf6e` | https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE | 2026-12-08 | HF API + LICENSE |
| S-03 | SmolLM3-3B: apache-2.0, ревизия `a07cc9a` | https://huggingface.co/HuggingFaceTB/SmolLM3-3B | 2026-12-08 | HF API |
| S-04 | Phi-4-mini-instruct: MIT, ревизия `cfbefac` | https://huggingface.co/microsoft/Phi-4-mini-instruct | 2026-12-08 | HF API |
| S-05 | Gemma 4 E2B/E4B (релиз 2026-03): `license: apache-2.0`, `license_link` → страница «Apache License 2.0 — Gemma Docs»; не gated; ревизии `4adf157`, `4ecc2ba` | https://huggingface.co/google/gemma-4-E2B-it · https://ai.google.dev/gemma/docs/gemma_4_license | 2026-12-08 | HF API + страница лицензии |
| S-06 | Gemma 3 1B: лицензия `gemma` (Gemma Terms of Use), gated=manual → **жёлтая**, исключена по Q4 | https://huggingface.co/google/gemma-3-1b-it | 2026-12-08 | HF API |
| S-07 | Llama 3.2 1B: лицензия `llama3.2`, gated=manual → **жёлтая**, исключена по Q4 | https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct | 2026-12-08 | HF API |
| S-08 | Ministral-3-3B-Instruct-2512: apache-2.0; веса instruct-версии в FP8, мультимодальная; в списке языков карточки нет ru/kk | https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 | 2026-12-08 | HF API + README |
| S-09 | Granite-4.2-3B: apache-2.0, ревизия `4e9c275` | https://huggingface.co/ibm-granite/granite-4.2-3b | 2026-12-08 | HF API |
| S-10 | LFM2.5-1.2B-Instruct: лицензия `other` (LFM Open License) → **жёлтая**, исключена по Q4 | https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct | 2026-12-08 | HF API |
| S-11 | Belebele: CC-BY-SA-4.0 (**жёлтая для данных**: используем только для оценки, не для обучения, не распространяем), ревизия `c8e56b6` | https://huggingface.co/datasets/facebook/belebele | 2026-12-08 | HF API |
| S-12 | FLORES+: CC-BY-SA-4.0, gated=auto (нужен токен HF) → в этой среде не загружается | https://huggingface.co/datasets/openlanguagedata/flores_plus | 2026-12-08 | HF API |
| S-13 | Казахская латиница, ред. апреля 2021: ә→ä, ғ→ğ, ё→io, и/й→i, қ→q, ң→ñ, ө→ö, у→u, ұ→ū, ү→ü, һ/х→h, ц→ts, ч→tş, ш→ş, щ→ştş, ы→y, і→ı, ъ/ь — нет. Обратное преобразование неоднозначно (i→и/й, h→һ/х). Э/ю/я в таблице явно не даны → `[VERIFY]` (у нас e/iu/ia). **Нужна проверка носителем (Q8).** | https://en.wikipedia.org/wiki/Kazakh_alphabets (ссылки на указ https://legalacts.egov.kz/npa/view?id=8243312) | 2026-12-08 | Wikipedia raw, таблица 2021 |
| S-14 | Сент. 2026: МОН РК — «конкретных сроков перехода на латиницу нет» → в данных пользователей будет кириллица + неформальный транслит, а не только латиница-2021 | https://en.tengrinews.kz/kazakhstan_news/no-specific-deadlines-science-ministry-on-kazakh-languages-273436/ (через Wikipedia) | 2026-12-08 | вторичный источник `[VERIFY]` |
