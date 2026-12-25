"""F1 · factual exam from KazMMLU (MBZUAI/KazMMLU@567b9e3, CC-BY-NC-4.0: evaluation only, no question text goes to git).

OPEN: the question is asked as in the chat, without options; right = the answer names the right option and no wrong one.
CHOICE: the same kind of question with lettered options. Both take school science, geography and history in Kazakh and Russian.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/assistant"))
from knowledge import stems  # noqa: E402

SUBJECTS = ("Biology", "Chemistry", "Physics", "Geography", "Kazakh History", "World History")
NEEDS_OPTIONS = re.compile(
    r"қайсы|көрсет|сәйкес|дұрыс|бұрыс|жатады|жатпай|тән |болмайды|емес|келтір|төмендегі|берілген|сурет|кесте|мәтін|пайдалан|"
    r"из перечисл|какое из|какой из|какая из|какие из|кто из|котор|укажите|верн|неверн|соответств|относ|не явля|рисун|таблиц|текст|следующ|выбер|характерн|правильн|приведен|отрыв",
    re.I)  # fmt: skip


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xad", "").replace("\xa0", " ").replace("\u200b", "")).strip()


def load(folder: Path) -> list[dict[str, object]]:
    rows = []
    for f in sorted(folder.glob("*High School*test.csv")):
        for r in csv.DictReader(f.open(encoding="utf-8")):
            options = [clean(r[f"Option {c}"]) for c in "ABCDE" if clean(r[f"Option {c}"])]
            key = "ABCDE".find(r["Answer Key"].strip())
            subject = r["Subject"].replace("_", " ")
            if subject in SUBJECTS and 0 <= key < len(options):
                lang = "kk" if r["Language"] == "Kazakh" else "ru"
                rows.append({"id": f"{lang}-{subject.replace(' ', '')}-{r['ID']}", "lang": lang, "subject": subject, "q": clean(r["Question"]),
                             "options": options, "key": key})  # fmt: skip
    return rows


def open_question(r: dict[str, object]) -> bool:
    q, options = str(r["q"]), list(r["options"])  # type: ignore[call-overload]
    return (4 <= len(q.split()) <= 25 and "\\" not in q and not NEEDS_OPTIONS.search(q)
            and all(3 <= len(o) <= 40 and "\\" not in o and len(stems(o)) <= 4 and re.search(r"[^\W\d]{3}", o) for o in options)
            and len({tuple(stems(o)) for o in options}) == len(options))  # fmt: skip


def digest(q: str) -> bytes:
    return hashlib.sha256(q.lower().encode()).digest()


def half(r: dict[str, object]) -> str:
    return "dev" if digest(str(r["q"]))[0] % 2 == 0 else "test"


def pick(rows: list[dict[str, object]], name: str, per_cell: int) -> list[dict[str, object]]:
    """dev and test come from different halves by a hash of the question, so the same text is never in both."""
    part = [r for r in rows if half(r) == name]
    out, seen = [], set()
    for lang in ("kk", "ru"):
        for subject in SUBJECTS:
            cell = [r for r in part if r["lang"] == lang and r["subject"] == subject]
            random.Random(f"{name}{lang}{subject}").shuffle(cell)
            for r in cell:
                if r["q"] not in seen and sum(x["lang"] == lang and x["subject"] == subject for x in out) < per_cell:
                    seen.add(r["q"])
                    out.append(r)
    return out


def named(option: str, answer: str, exact: bool = False) -> bool:
    """Every word of the option is in the answer, whatever its ending; ``exact`` compares all six letters (нитриды / нитриты)."""
    have = stems(answer)
    return all(any(h == w or (not exact and len(w) >= 4 and h.startswith(w[: max(4, len(w) - 1)])) for h in have) for w in stems(option))


def right(r: dict[str, object], answer: str) -> bool:
    options, key = list(r["options"]), int(r["key"])  # type: ignore[call-overload]
    asked, gold = str(r["q"]), str(options[key])
    wrong = [o for i, o in enumerate(options) if i != key and named(o, answer, exact=True) and not named(o, asked) and not set(stems(o)) <= set(stems(gold))]
    return named(gold, answer) and not wrong


def with_options(r: dict[str, object]) -> str:
    lines = "\n".join(f"{c}) {o}" for c, o in zip("ABCDE", list(r["options"]), strict=False))  # type: ignore[call-overload]
    return f"{r['q']}\n{lines}\n" + ("Дұрыс жауаптың әрпін ғана жаз." if r["lang"] == "kk" else "Напиши только букву правильного ответа.")
