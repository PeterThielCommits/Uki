"""Builds the assistant's offline reference from Wikipedia dumps (wikimedia/wikipedia@b04c8d1, CC-BY-SA).

Usage: python benchmarks/build_knowledge.py --kk kk.parquet --out wiki-kk.db; the same with --ru ru-0[0-5].parquet --out wiki-ru.db   (needs pyarrow)
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/assistant"))
from knowledge import terms, title_key  # noqa: E402

# Old articles come first in the Russian dump and are the notable ones; of the later files only long articles are kept.
LIMITS = {"kk": [(300, 12000)], "ru": [(3000, 8000), (9000, 6000)]}
SIZE = 480  # characters in a passage: about 150-200 tokens of the model
TAIL = re.compile(r"^(?:Дереккөздер|Сілтемелер|Әдебиет|Пайдаланылған әдебиет\w*|Тағы қараңыз|Сыртқы сілтемелер|Примечания|Литература|Ссылки|См\. также|Источники)\s*$", re.M)


def passages(text: str) -> list[str]:
    """Sentences packed into passages."""
    out, now = [], ""
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", re.sub(r"\(\s*[,;]?\s*\)", "", line)).strip()
        if len(line) < 25:  # section names, crumbs of tables
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ0-9])", line):
            if now and len(now) + len(sentence) > SIZE:
                out.append(now)
                now = ""
            now = f"{now} {sentence}".strip()[: 2 * SIZE]
    if len(now) >= 40:
        out.append(now)
    return out


def articles(files: list[Path], limits: list[tuple[int, int]]) -> Iterator[tuple[str, str]]:
    """Title and text; ``limits`` is (shortest article, characters kept) per file, the last one for the rest."""
    import pyarrow.parquet as pq

    for i, f in enumerate(files):
        shortest, cap = limits[min(i, len(limits) - 1)]
        for batch in pq.ParquetFile(f).iter_batches(2000, columns=["title", "text"]):
            for r in batch.to_pylist():
                if len(r["text"]) >= shortest and not r["text"].startswith("REDIRECT"):
                    text = r["text"]
                    if found := TAIL.search(text):
                        text = text[: found.start()]
                    yield r["title"], text[:cap]


def build(db: sqlite3.Connection, lang: str, source: Iterator[tuple[str, str]], dictionary: bytes) -> int:
    db.execute(f"CREATE TABLE article_{lang}(id INTEGER PRIMARY KEY, title TEXT, key TEXT, lead INTEGER, size INTEGER)")
    db.execute(f"CREATE TABLE passage_{lang}(id INTEGER PRIMARY KEY, article INTEGER, text BLOB)")
    db.execute(
        f"CREATE VIRTUAL TABLE find_{lang} USING fts5(title, body, content='', tokenize='unicode61')"
    )
    n = 0
    for a, (title, text) in enumerate(source, 1):
        head, first = title_key(title, lang), n + 1
        for p in passages(text):
            n += 1
            c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, dictionary)
            db.execute(f"INSERT INTO passage_{lang} VALUES (?,?,?)", (n, a, c.compress(p.encode()) + c.flush()))
            db.execute(f"INSERT INTO find_{lang}(rowid, title, body) VALUES (?,?,?)", (n, head, " ".join(terms(p, lang))))
        if n >= first:
            db.execute(f"INSERT INTO article_{lang} VALUES (?,?,?,?,?)", (a, title, head, first, n + 1 - first))
    db.execute(f"CREATE INDEX name_{lang} ON article_{lang}(key)")
    db.execute(f"INSERT INTO find_{lang}(find_{lang}) VALUES ('optimize')")
    db.execute(f"CREATE VIRTUAL TABLE vocab_{lang} USING fts5vocab(find_{lang}, 'row')")
    db.execute(f"CREATE TABLE words_{lang}(term TEXT PRIMARY KEY, doc INTEGER) WITHOUT ROWID")
    db.execute(f"INSERT INTO words_{lang} SELECT term, doc FROM vocab_{lang} WHERE doc > 1")
    db.execute(f"DROP TABLE vocab_{lang}")
    db.execute("INSERT INTO meta VALUES (?,?)", (lang, n))
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kk", type=Path, nargs="*", default=[])
    ap.add_argument("--ru", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.unlink(missing_ok=True)
    db = sqlite3.connect(a.out)
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA page_size=8192; CREATE TABLE meta(lang TEXT, passages INTEGER); CREATE TABLE dictionary(data BLOB);")
    sample = []
    for files in (a.kk, a.ru):
        for i, (_, text) in enumerate(articles(files[:1], [(3000, 300)])):
            if i % 50 == 0:
                sample.append(text[:300])
            if len(sample) >= 60 * (1 + (files is a.ru)):
                break
    dictionary = "\n".join(sample).encode()[-32000:]
    db.execute("INSERT INTO dictionary VALUES (?)", (dictionary,))
    for lang, files in (("kk", a.kk), ("ru", a.ru)):
        if files:
            print(lang, build(db, lang, articles(files, LIMITS[lang]), dictionary), "passages", flush=True)
    db.commit()
    db.execute("VACUUM")
    print(f"{a.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
