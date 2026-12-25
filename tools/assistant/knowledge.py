"""Offline reference: Wikipedia passages in one SQLite file, found by words (BM25 over word beginnings).

Kazakh and Russian change word endings, so words are cut to their beginnings on both sides; Kazakh letters are folded, so a
question typed on a Russian keyboard finds the same passages. The file is built by benchmarks/build_knowledge.py.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

from prompt import YEAR, fold

STEM = 6
LEAD = 0.5  # weight of the opening of an article named in the question, before the share of the question its name covers
STOP = {
    "kk": "қандай қайсы кім не неше қанша қашан қайда қалай неге және мен бен пен үшін деп деген аталады болып табылады болады бар жоқ ең бір бұл осы сол ол "
    "қай туралы айт айтшы берші жаз түсіндір керек еді екен ма ме ба бе па пе да де та те атауы атаңыз анықтаңыз көрсетіңіз қысқа",
    "ru": "какой какая какое какие кто что где когда куда откуда почему зачем сколько как чем чего кем ли и в во на с со к ко по из от до для при о об про это этот эта эти "
    "был была были было есть быть является называется называют назови расскажи объясни скажи напиши коротко кратко самый самая самое самые а но или не за у же бы",
}  # fmt: skip


def stems(text: str) -> list[str]:
    return [w[:STEM] for w in re.findall(r"[a-zа-я0-9]+", fold(text))]


ENDING = {  # folded letters; cut only when three letters stay, and for Kazakh up to twice (possession, then case)
    "ru": re.compile(r"(?<=...)(?:иями|ями|ами|ого|его|ому|ему|ыми|ими|иях|ях|ах|ов|ев|ией|ей|ой|ий|ый|ая|яя|ое|ее|ые|ие|ую|юю|ом|ем|им|ым|ых|их|ам|ям|ия|ию|ии|[ыиаяоеуюьй])$"),
    "kk": re.compile(r"(?<=...)(?:[ндт][ыи]н|[дтн][ае]н|н?[дт][ае]|[гк][ае]|на|не|[ндт][ыи]|с[ыи]|[лдт][ае]р|[ыи])$"),
}


def terms(text: str, lang: str) -> list[str]:
    """The words as they are indexed: without the ending, then cut to STEM letters."""
    out = []
    for w in re.findall(r"[a-zа-я0-9]+", fold(text)):
        for _ in range(2 if lang == "kk" else 1):
            w = ENDING[lang].sub("", w)
        out.append(w[:STEM])
    return out


STOP_TERMS = {lang: {t for w in words.split() for t in terms(w, lang)} for lang, words in STOP.items()}


def query_terms(question: str, lang: str) -> list[str]:
    return [w for w in dict.fromkeys(terms(question, lang)) if w not in STOP_TERMS[lang]]


SENTENCE = re.compile(r"(?<=[.!?])(?<!\s\w\.)(?<!вв\.)(?<!гг\.)\s+(?=[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ«])")  # not after an initial or "г."


def title_key(title: str, lang: str) -> str:
    return " ".join(terms(title, lang))


@dataclass(frozen=True)
class Passage:
    title: str
    text: str
    score: float
    coverage: float  # share of the question's rarity-weighted words that the passage has


class Knowledge:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.lock = threading.Lock()
        self.docs = dict(self.db.execute("SELECT lang, passages FROM meta"))
        self.dictionary = self.db.execute("SELECT data FROM dictionary").fetchone()[0]

    def rarity(self, lang: str, words: list[str]) -> dict[str, float]:
        marks = ",".join("?" * len(words))
        found = dict(self.db.execute(f"SELECT term, doc FROM words_{lang} WHERE term IN ({marks})", words))
        return {w: math.log(1 + self.docs[lang] / (1 + found.get(w, 0))) for w in words}

    def search(self, question: str, lang: str, k: int = 3) -> list[Passage]:
        words = query_terms(question, lang)
        if not words or lang not in self.docs:
            return []
        with self.lock:
            rarity = self.rarity(lang, words)
            match = " OR ".join(f'"{w}"' for w in words)
            rows = self.db.execute(
                f"SELECT a.title, p.text, bm25(find_{lang}, 3.0, 1.0) AS s FROM find_{lang} f JOIN passage_{lang} p ON p.id = f.rowid "
                f"JOIN article_{lang} a ON a.id = p.article WHERE find_{lang} MATCH ? ORDER BY s LIMIT 40", (match,)).fetchall()  # fmt: skip
            named = [" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(i + 4, len(words)) + 1)]
            leads = self.db.execute(
                f"SELECT a.title, p.text, a.key FROM article_{lang} a JOIN passage_{lang} p ON p.id = a.lead WHERE a.key IN ({','.join('?' * len(named))}) "
                "ORDER BY a.size DESC LIMIT 20", named).fetchall()  # fmt: skip
        total, out = sum(rarity.values()), []
        best = -rows[0][2] if rows else 0.0
        subjects = {}  # the opening of the article the question names, the longest article of that name
        for title, blob, key in leads:
            subjects.setdefault(key, (title, blob, -best * (LEAD + sum(rarity[w] for w in key.split()) / total)))
        for title, blob, score in [*subjects.values(), *rows]:
            text = zlib.decompressobj(-15, self.dictionary).decompress(blob).decode()
            if any(text == p.text for p in out):
                continue
            have = set(terms(title + " " + text, lang))
            out.append(Passage(title, text, -score, sum(rarity[w] for w in words if w in have) / total))
        out.sort(key=lambda p: p.score * (0.3 + p.coverage), reverse=True)
        return out[:k]

    def reference(self, question: str, draft: str, lang: str, k: int = 4) -> list[Passage]:
        """Passages found by the question and, in turn, by the question with the first sentence of a draft answer.

        A draft names the thing the question only describes; a wrong draft costs half of the places.
        """
        first = re.split(r"(?<=[.!?])\s", draft.strip(), maxsplit=1)[0][:300]
        found = [self.search(question, lang, k)]
        if first:
            found.append(self.search(f"{question} {first}", lang, k))
        out: list[Passage] = []
        for place in range(k):
            for passages in found:
                if place < len(passages) and all(passages[place].text != p.text for p in out):
                    out.append(passages[place])
        return out[:k]

    def dated(self, question: str, draft: str, lang: str, k: int = 8) -> list[Passage]:
        """Sentences with a year, for "when": shorter than passages, so they come from more articles.

        The years of a draft are left out of the search: they are what is being checked.
        """
        first = YEAR.sub(" ", re.split(r"(?<=[.!?])\s", draft.strip(), maxsplit=1)[0][:300])
        words = query_terms(question, lang)
        if not words:
            return []
        rarity = self.rarity(lang, words)
        total = sum(rarity.values())
        passages = {p.text: p for text in (question, f"{question} {first}") for p in reversed(self.search(text, lang, 40))}
        best = max((p.score * (0.3 + p.coverage) for p in passages.values()), default=1.0) or 1.0
        out: dict[str, Passage] = {}
        for p in passages.values():
            title = set(terms(p.title, lang))
            for text in SENTENCE.split(p.text):
                if YEAR.search(text):
                    have = set(terms(text, lang))
                    said, covered = (sum(rarity[w] for w in words if w in known) / total for known in (have, have | title))
                    out.setdefault(text, Passage(p.title, text, said + covered + 0.5 * p.score * (0.3 + p.coverage) / best, covered))
        return sorted(out.values(), key=lambda p: p.score, reverse=True)[:k]
