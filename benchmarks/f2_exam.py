"""F2 · facts and dates: the assistant against F1's rule and against the bare model (KazMMLU, CC-BY-NC-4.0: only ids and scores go to git).

Usage: python benchmarks/f2_exam.py --mmlu DIR --home FOLDER --half dev --years 40 --facts 5 --skip seen.jsonl --out x.jsonl
FOLDER is an installed assistant (engine, model, wiki-*.db); it is started here. A date question has a year in every option;
F1's exam wanted a word there, so it had none. One run gives three answers to each: the model's own, F1's rule and the one of this assistant.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from benchmarks import f1_exam as exam  # noqa: E402
from benchmarks.f1_final import sign_test  # noqa: E402

YEAR = re.compile(r"(?<!\d)(?:1\d{3}|20[0-2]\d|[3-9]\d\d)(?!\d)")
ONLY_YEAR = re.compile(r"(?:в |во )?(?:1\d{3}|20[0-2]\d|[3-9]\d\d)(?:\s*[-–—]?\s*(?:г|гг|год|году|ж|жыл|жылы|жылдар[ыа]?|жылда))?\.?", re.I)


def questions(folder: Path) -> list[dict[str, object]]:
    out = []
    for r in exam.load(folder):
        q, options = str(r["q"]), [str(o) for o in list(r["options"])]  # type: ignore[call-overload]
        if ("History" in str(r["subject"]) and 4 <= len(q.split()) <= 25 and not exam.NEEDS_OPTIONS.search(q) and all(ONLY_YEAR.fullmatch(o) for o in options)
                and len({YEAR.findall(o)[0] for o in options}) == len(options) and not YEAR.search(q)):  # fmt: skip
            out.append({**r, "subject": "Year", "gold": YEAR.findall(options[int(r["key"])])[0]})  # type: ignore[call-overload]
    return out


def pick(rows: list[dict[str, object]], half: str, per_lang: int, seen: frozenset[str] = frozenset()) -> list[dict[str, object]]:
    out = []
    for lang in ("kk", "ru"):
        cell = {str(r["q"]): r for r in rows if r["lang"] == lang and exam.half(r) == half and r["id"] not in seen}
        out += [cell[q] for q in sorted(cell, key=exam.digest)[:per_lang]]
    return out


def right(gold: str, answer: str) -> bool:
    """The first year named is the right one: "founded in 1604, a town since 1629" is an answer to "when founded"."""
    return YEAR.findall(answer)[:1] == [gold]


def facts(folder: Path, half: str, per_cell: int, seen: frozenset[str]) -> list[dict[str, object]]:
    """F1's kind of question, those already used left out."""
    pool = [r for r in exam.load(folder) if exam.open_question(r)]
    used = {str(r["q"]) for r in pool if r["id"] in seen}
    return exam.pick([r for r in pool if str(r["q"]) not in used], half, per_cell) if per_cell else []


def f1_answer(mod: Any, bot: Any, talk: list[dict[str, str]], draft: str, sure: float) -> str:
    """What the assistant said before F2: passages, and only when the model is not sure."""
    if sure >= mod.SURE:
        return draft
    lang = mod.answer_language(talk[-1]["content"])
    found = bot.knowledge[lang].reference(talk[-1]["content"], draft, lang, 4)
    answer = "".join(bot.generate(bot.body(talk, mod.MAX_NEW, "", found), [])).split(mod.RESTART)[-1] if found else ""
    return draft if not answer or mod.says_not_found(answer) else answer


def compare(rows: list[dict[str, Any]], before: str, after: str) -> str:
    won, lost = sum(r[after] and not r[before] for r in rows), sum(r[before] and not r[after] for r in rows)
    return f"{after} against {before}: won {won} lost {lost} p={sign_test(won, lost):.2g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlu", type=Path, required=True)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--half", choices=("dev", "test"), default="dev")
    ap.add_argument("--years", type=int, default=40, help="date questions per language")
    ap.add_argument("--facts", type=int, default=5, help="other questions per subject and language")
    ap.add_argument("--skip", type=Path, nargs="*", default=[], help="files of questions already used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.home))
    mod = importlib.import_module("assistant")
    known, measure = [], mod.confidence
    mod.confidence = lambda tokens: (known.append(measure(tokens)), known[-1])[1]
    seen = frozenset(json.loads(line)["id"] for p in a.skip for line in p.read_text(encoding="utf-8").splitlines())
    rows = [*facts(a.mmlu, a.half, a.facts, seen), *pick(questions(a.mmlu), a.half, a.years, seen)]
    out: list[dict[str, Any]] = []
    bot = mod.Assistant(False)
    try:
        with a.out.open("w", encoding="utf-8") as f:
            for r in rows:
                t0, talk = time.time(), [{"role": "user", "content": str(r["q"])}]
                known.clear()
                raw, first = "", 0.0
                for piece in bot.stream(talk):
                    if not first and (mod.CHECKING in piece or mod.NOTE in piece):
                        first = time.time() - t0  # the own answer is complete and has been looked up
                    raw += piece
                took = round(time.time() - t0, 1)
                own, last = raw.split(mod.CHECKING)[0].split(mod.NOTE)[0].split(mod.RESTART)[-1], raw.split(mod.RESTART)[-1].split(mod.NOTE)[0]
                t1 = time.time()
                old = f1_answer(mod, bot, talk, own, known[0]) if known else own
                f1_took = round((first or took) + time.time() - t1, 1)
                good = [right(str(r["gold"]), v) if "gold" in r else exam.right(r, v) for v in (own, old, last)]
                row = {"id": r["id"], "kind": "year" if "gold" in r else "fact", "lang": r["lang"], "sure": round(known[0], 2) if known else None, "checked": mod.CHECKING in raw,
                       "unconfirmed": raw.endswith(mod.NOTE), **dict(zip(("own", "f1", "f2"), good, strict=True)), "s": took, "f1_s": f1_took}  # fmt: skip
                out.append(row)
                f.write(json.dumps({**row, "q": r["q"], "gold": r.get("gold") or list(r["options"])[int(r["key"])], "old": old, "raw": raw}, ensure_ascii=False) + "\n")
                f.flush()
    finally:
        bot.close()
    if a.scores:
        a.scores.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    for name in ("all", "fact", "year", "kk", "ru"):
        part = [r for r in out if name in ("all", r["lang"], r["kind"])]
        if not part:
            continue
        print(name, len(part), *(f"{k}={sum(r[k] for r in part)}" for k in ("own", "f1", "f2", "checked", "unconfirmed")), "|",
              compare(part, "f1", "f2"), "|", compare(part, "own", "f2"), "| median s", sorted(r["s"] for r in part)[len(part) // 2], "f1", sorted(r["f1_s"] for r in part)[len(part) // 2])  # fmt: skip


if __name__ == "__main__":
    main()
