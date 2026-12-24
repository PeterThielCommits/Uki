"""F1 · runs the exam against a llama-server with the assistant's own prompt. One JSON line per question; a run can be continued.

Usage: python benchmarks/f1_run.py --mmlu DIR --half dev --per-cell 10 --mode open --wiki wiki.db --k 2 --out run.jsonl --url http://127.0.0.1:8099
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/assistant")]
from knowledge import Knowledge  # noqa: E402
from prompt import system_prompt, with_reference  # noqa: E402

from benchmarks import f1_exam as exam  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlu", type=Path, required=True)
    ap.add_argument("--half", choices=("dev", "test"), default="dev")
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--mode", choices=("open", "choice"), default="open")
    ap.add_argument("--wiki", type=Path, nargs="*", default=[])
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--draft", choices=("no", "search", "show"), default="no", help="answer without reference first: search with it, or also show it")
    ap.add_argument("--lang", choices=("kk", "ru"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [r for r in exam.load(a.mmlu) if exam.open_question(r)]
    rows = [r for r in exam.pick(rows, a.half, a.per_cell) if a.lang in (None, r["lang"])]
    done = {json.loads(x)["id"] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    wikis = [Knowledge(p) for p in a.wiki]

    def say(question: str, user: str) -> str:
        body = {"messages": [{"role": "system", "content": system_prompt(question, today=dt.date(2026, 12, 24))}, {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": 200, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return str(json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"])

    def ask(r: dict[str, object]) -> dict[str, object]:
        kk, q = r["lang"] == "kk", str(r["q"])
        t0 = time.time()
        text = q if a.mode == "open" else exam.with_options(r)
        draft = say(q, text) if a.draft != "no" else ""
        found = [p for w in wikis for p in (w.reference(q, draft, str(r["lang"]), a.k) if draft else w.search(q, str(r["lang"]), a.k))][: a.k] if a.k else []
        user = with_reference(text, [(p.title, p.text) for p in found], kk, draft if a.draft == "show" else "") if found else text
        got = say(q, user)
        if a.mode == "open":
            ok = exam.right(r, got)
        else:
            ok = got.strip().upper().translate(str.maketrans("АВСЕ", "ABCE"))[:1] == "ABCDE"[int(r["key"])]  # type: ignore[call-overload]
        gold = str(list(r["options"])[int(r["key"])])  # type: ignore[call-overload]
        return {"id": r["id"], "lang": r["lang"], "subject": r["subject"], "ok": ok, "s": round(time.time() - t0, 1), "found": [p.title for p in found],
                "has": exam.named(gold, " ".join(p.title + " " + p.text for p in found)), "q": q, "gold": gold, "draft": draft, "a": got}  # fmt: skip

    with a.out.open("a") as f, ThreadPoolExecutor(a.threads) as pool:
        for x in pool.map(ask, [r for r in rows if r["id"] not in done]):
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()
    cells = defaultdict(list)
    for x in map(json.loads, a.out.read_text().splitlines()):
        for key in ("all", x["lang"], x["subject"], *(["found the answer"] if x["has"] else [])):
            cells[key].append(x["ok"])
    print(a.out.stem, " ".join(f"{k}={sum(v)}/{len(v)}" for k, v in cells.items()))


if __name__ == "__main__":
    main()
