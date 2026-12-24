"""F1 · word problems with a number as the answer (KazMMLU Math, Math Literacy; CC-BY-NC-4.0, for evaluation only, not in git).

Usage: python benchmarks/f1_sums.py --mmlu DIR --half dev --per-lang 20 --steps --out x.jsonl   (a llama-server runs on --url)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
import urllib.request
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/assistant")]
from prompt import step_by_step, system_prompt  # noqa: E402

NUMBER = re.compile(r"[−-]?\d+(?:[  ]\d{3})*(?:[.,]\d+)?")


def value(text: str) -> Fraction:
    return Fraction(re.sub(r"[  ]", "", text).replace(",", ".").replace("−", "-"))


def problems(folder: Path) -> list[dict[str, str]]:
    out = {}
    for path in sorted(folder.glob("Math*__test.csv")):
        lang = "kk" if "in kaz" in path.name else "ru"
        for r in csv.DictReader(path.open(encoding="utf-8")):
            q, gold = r["Question"].replace("\xa0", " ").strip(), r["Option " + r["Answer Key"].strip()].replace("\xa0", " ").strip()
            found = NUMBER.findall(gold)
            if "\\" in q + gold or "\n" in q or len(q.split()) < 8 or len(found) != 1 or len(NUMBER.findall(q)) < 2 or len(gold) > 20:
                continue
            key = hashlib.sha256(q.encode()).hexdigest()
            out[key] = {"id": f"{lang}-{r['ID']}", "lang": lang, "q": q, "gold": gold, "half": "dev" if int(key[:8], 16) % 2 else "test", "key": key}
    return sorted(out.values(), key=lambda r: r["key"])


def right(gold: str, answer: str) -> bool:
    """The last number of the answer is the right one, or the only bold one is."""
    answer = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", answer.replace("\xa0", " "))
    want, found = value(NUMBER.findall(gold)[0]), NUMBER.findall(answer)
    marked = re.findall(r"(?:Ответ|Жауабы|Жауап)\W*(.*)", answer) or re.findall(r"\*\*(.+?)\*\*", answer)
    last = NUMBER.findall(marked[-1]) if marked else found[-1:]
    return bool(last) and any(abs(value(x) - want) <= abs(want) / 1000 for x in (last[0], last[-1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlu", type=Path, required=True)
    ap.add_argument("--half", choices=("dev", "test"), default="dev")
    ap.add_argument("--per-lang", type=int, default=20)
    ap.add_argument("--steps", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pool = [r for r in problems(a.mmlu) if r["half"] == a.half]
    rows = [r for lang in ("kk", "ru") for r in [p for p in pool if p["lang"] == lang][: a.per_lang]]
    done = {}
    with a.out.open("w", encoding="utf-8") as f:
        for r in rows:
            t0, kk = time.time(), r["lang"] == "kk"
            body = {"messages": [{"role": "system", "content": system_prompt(r["q"], today=dt.date(2026, 12, 24))},
                                 {"role": "user", "content": step_by_step(r["q"], kk) if a.steps else r["q"]}],
                    "temperature": 0, "max_tokens": 600, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
            req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            got = str(json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"])
            done[r["id"]] = right(r["gold"], got)
            f.write(json.dumps({"id": r["id"], "ok": done[r["id"]], "s": round(time.time() - t0, 1), "q": r["q"], "gold": r["gold"], "a": got}, ensure_ascii=False) + "\n")
            f.flush()
    print(a.out.stem, f"{sum(done.values())}/{len(done)}", *(f"{g}={sum(v for k, v in done.items() if k.startswith(g))}" for g in ("kk", "ru")))


if __name__ == "__main__":
    main()
