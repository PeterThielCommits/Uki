"""What the local chat tells the model: one language per request, chosen by the program and not by the model."""

from __future__ import annotations

import re

KK_LETTERS = re.compile("[әғқңөұүһі]")
# Kazakh typed on a Russian keyboard; none of these is a Russian word.
KK_WORDS = frozenset({
    "сен", "сениң", "сенин", "сенде", "кимсин", "кимсиң", "кимсиз", "калай", "калайсын", "калайсыз", "салем", "саламатсызба",
    "казакша", "кандай", "кайда", "кайсы", "неше", "канша", "маган", "саған", "саган", "менин", "рахмет", "ракмет",
    "айтшы", "болады", "неге", "берши", "комектес", "жаксы", "аласын",
})  # fmt: skip

KK = (
    "Сенің атың — Uki. Сен осы компьютерде интернетсіз жұмыс істейтін жасанды интеллект көмекшісісің, адам емессің.\n"
    "Тек қазақ тілінде, сауатты әрі түсінікті жауап бер.\n"
    "Бірден нақты жауап бер: бір-үш қысқа сөйлем. Тек сұраса ғана толық түсіндір.\n"
    "Ойдан шығарма. Білмесең немесе сенімді болмасаң, «Нақты білмеймін» де.\n"
    "Анықтама: Қазақстанның астанасы — Астана (бұрынғы атауы — Нұр-Сұлтан)."
)
RU = (
    "Тебя зовут Uki. Ты ИИ-помощник, который работает на этом компьютере без интернета, ты не человек.\n"
    "Отвечай только по-русски, грамотно и понятно.\n"
    "Сразу давай точный ответ: одно-три коротких предложения. Подробно объясняй, только если просят.\n"
    "Не выдумывай. Если не знаешь или не уверен, скажи: «Точно не знаю».\n"
    "Справка: столица Казахстана — Астана (прежнее название — Нур-Султан)."
)


def is_kk(text: str) -> bool:
    low = text.lower()
    return bool(KK_LETTERS.search(low)) or any(w in KK_WORDS for w in re.findall("[а-яё]+", low))


def system_prompt(question: str, previous: str = "") -> str:
    """The language of the question; a question without a letter of its own ("2+2?") keeps the previous one."""
    text = question if re.search("[а-яёәғқңөұүһі]", question.lower()) else previous
    return KK if is_kk(text) else RU
