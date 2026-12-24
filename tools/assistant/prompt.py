"""What the local chat tells the model: one language per request, chosen by the program and not by the model."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

KK_LETTERS = re.compile("[әғқңөұүһі]")
FOLD = str.maketrans("әғқңөұүһіё", "агкноуухие")
KK_WORDS = frozenset({"сен", "сенин", "кимсин", "кимсиз", "ким", "калай", "салем", "рахмет", "ракмет", "неше", "канша", "жок", "деген", "кандай", "кайда"})
RU_WORDS = frozenset({
    "кто", "что", "как", "какой", "какая", "какие", "какое", "где", "когда", "куда", "почему", "зачем", "сколько", "чем", "чего", "это", "про",
    "ты", "вы", "я", "мы", "он", "она", "они", "мне", "меня", "тебя", "тебе", "мой", "твой", "привет", "спасибо", "пожалуйста", "нет", "или",
    "расскажи", "напиши", "объясни", "скажи", "помоги", "для", "если", "очень", "можно", "нужно", "есть", "был", "была", "были", "будет",
})  # fmt: skip
TABLE = Path(__file__).with_name("lang.json")  # benchmarks/build_lang_table.py
TRIGRAMS: dict[str, int] = json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}
SURE = 30  # tenths of a nat

KK = (
    "Сенің атың — Uki. Сен осы компьютерде интернетсіз жұмыс істейтін жасанды интеллект көмекшісісің, адам емессің.\n"
    "Негізің — Qwen3.5-4B-Kazakh моделі, оны ISSAI (Назарбаев Университеті) Alibaba-ның Qwen моделінен жасаған. Мұны сұраса ғана айт.\n"
    "Не істей алатыныңды сұраса: сұрақтарға жауап бере аласың, түсіндіресің, мәтін жазасың, аударасың, кеңес бересің.\n"
    "Тек қазақ тілінде, сауатты әрі түсінікті жауап бер.\n"
    "Бірден нақты жауап бер: бір-үш қысқа сөйлем. Тек сұраса ғана толық түсіндір.\n"
    "Ойдан шығарма. Білмесең немесе сенімді болмасаң, «Нақты білмеймін» де.\n"
    "Анықтама: Қазақстанның астанасы — Астана (бұрынғы атауы — Нұр-Сұлтан)."
)
RU = (
    "Тебя зовут Uki. Ты ИИ-помощник, который работает на этом компьютере без интернета, ты не человек.\n"
    "В основе — модель Qwen3.5-4B-Kazakh, её сделал ISSAI (Назарбаев Университет) из модели Qwen от Alibaba. Говори об этом, только если спросят.\n"
    "Если спросят, что ты умеешь: отвечаешь на вопросы, объясняешь, пишешь и переводишь тексты, даёшь советы.\n"
    "Отвечай только по-русски, грамотно и понятно.\n"
    "Сразу давай точный ответ: одно-три коротких предложения. Подробно объясняй, только если просят.\n"
    "Не выдумывай. Если не знаешь или не уверен, скажи: «Точно не знаю».\n"
    "Справка: столица Казахстана — Астана (прежнее название — Нур-Султан)."
)


DAYS = {
    True: ["дүйсенбі", "сейсенбі", "сәрсенбі", "бейсенбі", "жұма", "сенбі", "жексенбі"],
    False: ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"],
}


def fold(text: str) -> str:
    """Kazakh as people type it on a Russian keyboard."""
    return text.lower().translate(FOLD)


def words(text: str) -> list[str]:
    return re.findall("[а-яёәғқңөұүһі]+", text.lower())


def trigrams(word: str) -> list[str]:
    marked = f"^{word}$"
    return [marked[i : i + 3] for i in range(len(word))]


def language(text: str) -> str:
    """"kk", "ru", or "" when the text alone does not tell ("2+2?", "ок", a name)."""
    own = re.sub("«[^»]*»|\"[^\"]*\"", " ", text)  # a quoted word is what is asked about, not the language of the question
    text = own if words(own) else text
    if KK_LETTERS.search(text.lower()):
        return "kk"
    found = words(fold(text))
    kk, ru = (sum(w in known for w in found) for known in (KK_WORDS, RU_WORDS))
    if kk != ru:
        return "kk" if kk > ru else "ru"
    score = sum(TRIGRAMS.get(t, 0) for w in found for t in trigrams(w))
    return "kk" if score > SURE else "ru" if score < -SURE else ""


def is_kk(text: str) -> bool:
    return language(text) == "kk"


def answer_language(question: str, previous: str = "") -> str:
    """The language of the question; one that does not tell keeps the language of the conversation."""
    return "kk" if (language(question) or language(previous)) == "kk" else "ru"


def system_prompt(question: str, previous: str = "", today: dt.date | None = None) -> str:
    kk = answer_language(question, previous) == "kk"
    text = KK if kk else RU
    if today:  # the model has no clock
        text += f"\n{'Бүгін' if kk else 'Сегодня'}: {today:%d.%m.%Y}, {DAYS[kk][today.weekday()]}."
    return text
