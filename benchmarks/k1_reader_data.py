"""K1 · examples of reading the reference, made from Wikipedia passages by the model itself (llama-server with 8 slots).

Usage: python benchmarks/k1_reader_data.py --dbs FOLDER --per-lang 700 --out k1.jsonl   (Colab T4; --url is the engine)
A random passage -> a question and a short answer with the passage in view -> the assistant's own search for that question ->
the prompt the assistant would send -> the answer the model gives when it sees the right passage alone. ``hard``: with all the
passages it answers wrong today. No question of an exam is used. A part of the examples has no answer among the passages: there
the target says so.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/assistant")]
from knowledge import Knowledge  # noqa: E402
from prompt import language, says_not_found, system_prompt, wants_reference, with_reference  # noqa: E402

from benchmarks.f1_exam import named  # noqa: E402

ASK = {
    "ru": "Отрывок из статьи «{t}»:\n{p}\n\nПридумай один школьный вопрос, на который отвечает этот отрывок. Вопрос должен быть понятен без отрывка: назови в нём, о ком или о чём "
    "речь. Не начинай с «Какой из». Ответ: одно-четыре слова или число точно из отрывка, которых нет в вопросе. Верни только JSON с ключами \"question\" и \"answer\".",
    "kk": "«{t}» мақаласынан үзінді:\n{p}\n\nОсы үзінді жауап беретін бір мектеп сұрағын ойлап тап. Сұрақ үзіндісіз түсінікті болсын: кім немесе не туралы екенін ата. "
    "Жауап: үзіндідегі дәл бір-төрт сөз немесе сан, ол сұрақта болмасын. Тек JSON қайтар, кілттері \"question\" және \"answer\".",
}
UNKNOWN = {"ru": "Точно не знаю: в отрывках этого нет.", "kk": "Нақты білмеймін: үзінділерде бұл жоқ."}
ABOUT_TEXT = re.compile(r"отрыв|текст|статье|үзінді|мәтін|мақала", re.I)


def ask(url: str, messages: list[dict[str, str]], most: int, json_only: bool = False) -> str:
    body: dict[str, Any] = {"messages": messages, "temperature": 0, "max_tokens": most, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    if json_only:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return str(json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]).strip()


def talk(question: str, text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt(question)}, {"role": "user", "content": text}]


def passages(k: Knowledge, lang: str, n: int, rng: random.Random) -> list[tuple[str, str]]:
    """Passages of 200-700 letters from the first ones of their articles, where the facts are; one from an article."""
    out: list[tuple[str, str]] = []
    articles = k.db.execute(f"SELECT title, lead, size FROM article_{lang} WHERE size >= 4").fetchall()
    for title, lead, size in rng.sample(articles, min(len(articles), 3 * n)):
        blob = k.db.execute(f"SELECT text FROM passage_{lang} WHERE id = ?", (lead + rng.randrange(min(4, size)),)).fetchone()[0]
        text = zlib.decompressobj(-15, k.dictionary).decompress(blob).decode()
        if 200 <= len(text) <= 700:
            out.append((title, text))
    return out[:n]


def example(url: str, k: Knowledge, lang: str, title: str, text: str, rng: random.Random) -> dict[str, Any] | str:
    """The example, or why there is none."""
    kk = lang == "kk"
    try:
        made = json.loads(ask(url, [{"role": "user", "content": ASK[lang].format(t=title, p=text)}], 160, True))
        q, a = str(made["question"]).strip(), str(made["answer"]).strip().rstrip(".")
    except (ValueError, KeyError, TypeError):
        return "no json"
    if not (15 <= len(q) <= 220 and 2 <= len(a) <= 60) or ABOUT_TEXT.search(q) or not wants_reference(q) or language(q) != lang:
        return "question"
    if a.lower() not in text.lower() or named(a, q):
        return "answer not in the passage"
    alone = ask(url, talk(q, with_reference(q, [(title, text)], kk)), 200)
    if says_not_found(alone) or not named(a, alone):
        return "teacher"
    draft = ask(url, talk(q, q), 120)
    found = [(p.title, p.text) for p in k.reference(q, draft, lang, 4)]
    there = any(t == text for _, t in found)
    has = any(named(a, f"{t} {x}") for t, x in found)
    kind = "found" if there else "other passage" if has else "absent"
    if kind == "other passage" or (kind == "absent" and rng.random() < 0.5):  # the right one takes a random place
        found = found[:3]
        found.insert(rng.randrange(len(found) + 1), (title, text))
        kind = "put in"
    target, user = UNKNOWN[lang] if kind == "absent" else alone, with_reference(q, found, kk)
    read = ask(url, talk(q, user), 200)  # what it says today
    hard = not says_not_found(read) if kind == "absent" else says_not_found(read) or not named(a, read)
    return {"lang": lang, "kind": kind, "hard": hard, "q": q, "gold": a, "own": named(a, draft), "user": user, "target": target}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs", type=Path, required=True)
    ap.add_argument("--per-lang", type=int, default=700, help="passages tried")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    log = a.out.with_suffix(".tried")  # one line for every passage: a stopped run goes on from here
    done = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    seen = {(x["lang"], x["i"]) for x in done}
    counts = Counter(f"{x['lang']} {x['what']}" for x in done)
    with a.out.open("a", encoding="utf-8") as f, log.open("a", encoding="utf-8") as tried, ThreadPoolExecutor(8) as pool:
        for lang in ("kk", "ru"):
            k, rng = Knowledge(a.dbs / f"wiki-{lang}.db"), random.Random(f"{a.seed}{lang}")
            jobs = [(i, t, x) for i, (t, x) in enumerate(passages(k, lang, a.per_lang, rng)) if (lang, i) not in seen]
            made = pool.map(lambda j: example(a.url, k, lang, j[1], j[2], random.Random(f"{a.seed}{lang}{j[0]}")), jobs)  # noqa: B023
            for (i, _, _), got in zip(jobs, made, strict=True):
                what = got if isinstance(got, str) else got["kind"] + " hard" * got["hard"]
                if not isinstance(got, str):
                    f.write(json.dumps(got, ensure_ascii=False) + "\n")
                    f.flush()
                tried.write(json.dumps({"lang": lang, "i": i, "what": what}) + "\n")
                tried.flush()
                counts[f"{lang} {what}"] += 1
            print(lang, dict(counts), flush=True)
    print("DATA DONE", flush=True)


if __name__ == "__main__":
    main()
