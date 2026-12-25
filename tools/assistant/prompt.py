"""What the local chat tells the model: one language per request, chosen by the program and not by the model."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

from arithmetic import calculation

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


def wants_json(question: str) -> bool:
    """"Reply with JSON only": the engine then allows nothing but a JSON object."""
    text = question.lower()
    return "json" in text and re.search(r"\b(?:только|тек|only)\b", text) is not None and not re.search("массив|тізім|array", text)


NO_LOOKUP = re.compile(  # requests to write, translate or advise, and talk about the two of us: an encyclopedia does not help
    r"\b(?:напиши|сочини|придумай|составь|переведи|перевод|переводится|исправь|перепиши|сократи|перескажи|посоветуй|помоги|реши|реши[тм]|код|программу|"
    r"ты|тебя|тебе|твой|твоя|твоё|твои|тобой|вы|вас|вам|ваш|ваша|ваше|ваши|привет|здравствуй\w*|спасибо|пожалуйста|сегодня|завтра|вчера|"
    r"жаз|жазып|жазшы|аудар|аударшы|аудармасы|құрастыр\w*|ойлап|түзет|қысқарт|кеңес бер|көмектесші|көмектесіңіз|"
    r"сен|сенің|сені|саған|сенде|сіз|сіздің|сізге|өзің|өзіңіз|сәлем\w*|рахмет|бүгін|ертең|кеше|"
    r"я|мне|меня|мной|мой|моя|моё|мои|маған|мені|менің|\w*[әғқңөұүһі]\w*(?:мын|мін|пын|пін|сың|сің|дым|дім|тым|тім))\b|орысша|қазақша|ағылшынша|по-русски|по-казахски|по-английски",
)
OF_US = re.compile(r"\b(?:сен|сенин|озин|салем|калайсын|кимсин|кимсиз|аударшы|жазшы)\b")  # the same, typed without Kazakh letters


def wants_reference(question: str) -> bool:
    """A question of fact: these are looked up in the offline Wikipedia before the answer."""
    text = question.strip().lower()
    if len(words(text)) < 2 or len(text) > 400 or "\n" in text or calculation(text) or "json" in text or wants_steps(question):
        return False
    return NO_LOOKUP.search(text) is None and OF_US.search(fold(text)) is None


def wants_steps(question: str) -> bool:
    """A word problem: at least two numbers that are not years, and something to find."""
    text = re.sub(r"(\d)\s?[–—-]\s?\d+(?:[.,]\d+)?", r"\1", question.strip().lower())  # "50–150" is one number
    numbers = [n for n in re.findall(r"\d+(?:[.,]\d+)?", text) if not re.fullmatch(r"1\d{3}|20\d\d", n)]
    return len(numbers) >= 2 and len(words(text)) >= 6 and not calculation(text) and "json" not in text and NO_LOOKUP.search(text.replace("реши", "")) is None


YEAR = re.compile(r"(?<!\d)(?:1\d{3}|20[0-2]\d|[3-9]\d\d)(?!\d)")
WHEN = re.compile(
    r"\bкогда\b|\bв как(?:ом|их) год(?:у|ах)\b|\bкакого года\b|\bкакой год\b|\bгод \w+(?:ия|ения|ки)\b|\bдата\b|\bв\W*$|"
    r"\bқашан\b|\b(?:қай|қандай|нешінші) жыл\w*|\bжыл(?:ы|дары)?\W*$|\bмерзімі?\W*$|\bкезеңі?\W*$", re.I)  # fmt: skip
WHEN_FOLDED = re.compile(r"\bкашан\b|\b(?:кай|кандай|нешинши) жыл\w*")  # the same, typed without Kazakh letters


def asks_when(question: str) -> bool:
    """A question whose answer is a date: small models name wrong years with full confidence, so these are always checked."""
    return WHEN.search(question.strip()) is not None or WHEN_FOLDED.search(fold(question)) is not None


REFERS = frozenset(fold("он она оно они его её ее ему ей их им нём нем ней там тогда этот эта это эти ол оны оның оған онда одан олар олардың сонда бұл мұны").split())


def search_text(question: str, previous: str) -> str:
    """The words to look up; "а когда он умер?" needs the question before it."""
    asked = words(fold(question))
    return f"{previous} {question}" if previous and (REFERS & set(asked) or asked[:1] in (["а"], ["ал"])) else question


def system_prompt(question: str, previous: str = "", today: dt.date | None = None) -> str:
    kk = answer_language(question, previous) == "kk"
    text = KK if kk else RU
    if today:  # the model has no clock
        text += f"\n{'Бүгін' if kk else 'Сегодня'}: {today:%d.%m.%Y}, {DAYS[kk][today.weekday()]}."
    if done := calculation(question):
        text += f"\n{'Дәл есеп' if kk else 'Точный расчёт'}: {done}."
    return text


def with_reference(question: str, passages: list[tuple[str, str]], kk: bool, draft: str = "") -> str:
    """The question with what the offline Wikipedia says; the passages may be about something else, and the model is told so.

    With a draft (the model's own answer) the passages only correct it: what a small model knows by itself it knows better
    than it reads.
    """
    notes = "\n".join(f"[{title}] {text}" for title, text in passages)
    if kk:
        head = f"Уикипедиядан үзінділер (сұраққа қатысы болмауы мүмкін):\n{notes}\n\nСұрақ: {question}\n"
        if draft:
            return head + f"Алдын ала жауап: {draft}\nЖауапты тексер: үзінділер дәл осы сұраққа басқаша жауап берсе, түзет; әйтпесе алдын ала жауапты қайтала. Үзінділерді айтпа."
        return head + "Үзіндіде жауап болса, соған сүйен. Болмаса, өз біліміңмен жауап бер, үзінділерді айтпа."
    head = f"Отрывки из Википедии (могут быть не по теме):\n{notes}\n\nВопрос: {question}\n"
    if draft:
        return head + f"Черновой ответ: {draft}\nПроверь его: если отрывки отвечают именно на этот вопрос иначе, исправь; если нет, повтори черновой ответ. Отрывки не упоминай."
    return head + "Если ответ есть в отрывках, опирайся на них. Если нет, ответь по своим знаниям и не упоминай отрывки."


NOT_FOUND = re.compile(r"отрыв(?:ок|к)|үзінді|(?:точно|нақты) (?:не знаю|білмеймін)|не (?:содержится|упомина\w+)|нет (?:информации|сведений|данных)|(?:ақпарат|мәлімет|дерек) (?:жоқ|берілмеген)", re.I)


def says_not_found(answer: str) -> bool:
    """The answer is about the passages and not about the question: the model's own answer is better."""
    return NOT_FOUND.search(answer) is not None


def step_by_step(question: str, kk: bool) -> str:
    if kk:
        return f"{question}\n\nЕсепті қысқа қадамдармен шығар: әр қадамда бір амал. Соңғы жолда тек «Жауабы: …» деп жаз."
    return f"{question}\n\nРеши короткими шагами: в каждом шаге одно действие. В последней строке напиши только «Ответ: …»."
