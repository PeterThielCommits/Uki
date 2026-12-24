"""Builds tools/assistant/lang.json: log-odds of letter trigrams, Kazakh vs Russian, from Belebele (CC-BY-SA-4.0).

Kazakh letters are folded to the Russian ones people type instead, so the table also reads "сен кимсин". A quarter of the
passages is held out. Usage: python benchmarks/build_lang_table.py --kk kaz_Cyrl.jsonl --ru rus_Cyrl.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ASSISTANT = Path(__file__).resolve().parents[1] / "tools/assistant"
sys.path.insert(0, str(ASSISTANT))
from prompt import fold, trigrams, words  # noqa: E402

FIELDS = ("flores_passage", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4")


def sentences(rows: list[dict[str, str]], held: set[str], want_held: bool) -> list[str]:
    return sorted({s.strip() for r in rows if (r["link"] in held) == want_held for f in FIELDS for s in re.split(r"[.!?]\s", r[f]) if s.strip()})


def counts(texts: list[str]) -> Counter[str]:
    out: Counter[str] = Counter()
    for w, n in Counter(w for s in texts for w in words(fold(s))).items():
        for t in trigrams(w):
            out[t] += min(n, 20) ** 0.5  # type: ignore[assignment]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kk", type=Path, required=True)
    ap.add_argument("--ru", type=Path, required=True)
    a = ap.parse_args()
    kk, ru = ([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] for p in (a.kk, a.ru))
    links = sorted({r["link"] for r in ru})
    random.Random(0).shuffle(links)
    held = set(links[: len(links) // 4])
    ck, cr = counts(sentences(kk, held, False)), counts(sentences(ru, held, False))
    nk, nr = sum(ck.values()), sum(cr.values())
    table = {}
    for t in sorted(set(ck) | set(cr)):
        v = math.log((ck[t] + 0.5) / nk) - math.log((cr[t] + 0.5) / nr)
        if ck[t] + cr[t] >= 8 and abs(v) >= 0.8:
            table[t] = round(10 * max(-4.0, min(4.0, v)))
    (ASSISTANT / "lang.json").write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    import prompt

    prompt.TRIGRAMS = table
    for name, rows, kazakh in (("kk", kk, True), ("ru", ru, False)):
        texts = [" ".join(words(fold(s))[:4]) for s in sentences(rows, held, True) if len(words(s)) >= 2]
        print(name, len(texts), "held-out openings, taken for the wrong language:", round(sum(prompt.is_kk(t) != kazakh for t in texts) / len(texts), 4))


if __name__ == "__main__":
    main()
