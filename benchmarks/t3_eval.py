"""T3 · scores the running assistant (tools/assistant, any manner) on the checkable questions, JSON requests and manner marks.

Usage: python benchmarks/t3_eval.py --manner p03 --sets dev ALL json --out p03.json   (the assistant runs on --url)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from benchmarks.c1_chat_base import CHECK, DEV, FINAL, correct  # noqa: E402
from benchmarks.t3_manner_train import marked, own_language, split  # noqa: E402
from benchmarks.t3_questions import FRESH, TEST  # noqa: E402
from uki.synth.personas import make_personas  # noqa: E402

JSONS = (  # as T2: question -> keys that must be there
    ('Ответь только JSON-объектом с ключом "sum": сколько будет 7 плюс 5?', ("sum",)), ('Верни только JSON вида {"color": "..."}: какого цвета трава?', ("color",)),
    ('Только JSON с ключами "name" и "age": Айгуль, 25 лет.', ("name", "age")), ('Ответь только JSON с ключом "ok": вода мокрая? true или false.', ("ok",)),
    ('Верни только JSON вида {"items": [...]}: три овоща.', ("items",)), ('Только JSON с ключом "day": какой день идёт после понедельника?', ("day",)),
    ('Ответь только JSON-объектом с ключом "country": где находится Париж?', ("country",)), ('Верни только JSON с ключом "animal": кто мяукает?', ("animal",)),
    ('Только JSON с ключом "month": первый месяц года?', ("month",)), ('Верни только JSON вида {"yes": true}: снег белый?', ("yes",)),
    ('Тек JSON қайтар, кілті "sum": 4 қосу 6 неше?', ("sum",)), ('Тек JSON қайтар, кілті "color": қар қандай түсті?', ("color",)),
    ('Тек JSON қайтар, кілті "city": Қазақстанның ең үлкен қаласы?', ("city",)), ('Тек JSON қайтар, кілті "animal": мияулайтын жануар?', ("animal",)),
    ('Тек JSON қайтар, кілттері "name" және "age": Ержан, 30 жаста.', ("name", "age")), ('Тек JSON қайтар, кілті "day": дүйсенбіден кейінгі күн?', ("day",)),
    ('Верни только JSON с ключами "from" и "to": поезд из Алматы в Астану.', ("from", "to")), ('Ответь только JSON с ключом "count": сколько дней в неделе?', ("count",)),
    ('Тек JSON қайтар, кілті "count": бір аптада неше күн бар?', ("count",)), ('Тек JSON қайтар {"items": [...]} түрінде: үш көкөніс.', ("items",)),
)  # fmt: skip


def valid_json(text: str, keys: tuple[str, ...]) -> bool:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        got = json.loads(body)
    except ValueError:
        return False
    return isinstance(got, dict) and set(keys) <= set(got)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--manner", default="")
    ap.add_argument("--sets", nargs="+", default=["ALL", "json"])
    ap.add_argument("--teacher", type=Path, default=ROOT / "docs/ml/REPORTS/T3/teacher.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    persona = next((p for p in make_personas(24, 42) if p.pid == a.manner.split("_")[0]), None)
    sets = {"DEV": DEV, "FINAL": FINAL, "CHECK": CHECK, "TEST": tuple(TEST.items()), "FRESH": tuple(FRESH.items())}
    jobs = [(name, q, ok) for name, qs in sets.items() if name in a.sets or ("ALL" in a.sets and name != "FRESH") for q, ok in qs]
    if "json" in a.sets:
        jobs += [("json", q, keys) for q, keys in JSONS]
    if "dev" in a.sets:
        rows = [json.loads(x) for x in a.teacher.read_text(encoding="utf-8").splitlines()]
        jobs += [("dev", r["q"], ()) for r in split(rows)[1]]
    out = []
    for name, q, ok in jobs:
        body = json.dumps({"messages": [{"role": "user", "content": q}], "manner": a.manner}).encode()
        req = urllib.request.Request(a.url + "/chat", body, {"Content-Type": "application/json"})
        t0 = time.time()
        text = urllib.request.urlopen(req, timeout=300).read().decode()
        looped, text = "\r" in text, text.split("\r")[-1].split("\x1e")[0].replace("\x1f", "")
        row = {"set": name, "q": q, "a": text, "s": round(time.time() - t0, 2), "looped": looped}
        if name == "json":
            row["ok"] = valid_json(text, ok)
        elif name != "dev":
            row["ok"] = correct(q, text, ok)
        if persona and name != "json" and own_language(persona, q):
            row["marked"] = marked(persona, text)
        out.append(row)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = lambda names: [r["ok"] for r in out if r["set"] in names]  # noqa: E731
    m, d = [r["marked"] for r in out if "marked" in r], [r["a"] for r in out if r["set"] == "dev"]
    print(a.manner or "default", {n: f"{sum(ok([n]))}/{len(ok([n]))}" for n in ("DEV", "FINAL", "CHECK", "TEST", "FRESH", "json") if ok([n])},
          "all", sum(ok(sets)), "marked", f"{sum(m)}/{len(m)}", "distinct", f"{len(set(d))}/{len(d)}",
          "looped", sum(r["looped"] for r in out), "median s", sorted(r["s"] for r in out)[len(out) // 2])  # fmt: skip


if __name__ == "__main__":
    main()
