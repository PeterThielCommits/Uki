"""F1 · the running assistant (tools/assistant with wiki-kk.db and wiki-ru.db) on facts and word problems.

Usage: python benchmarks/f1_final.py --mmlu DIR --half test --per-cell 20 --sums 40 --out test.jsonl
The model's own answer comes before the checked one in the same reply, so one run gives both. The questions are
KazMMLU's (CC-BY-NC-4.0): only ids and scores go to git (``--scores``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/assistant")]
from benchmarks import f1_exam as exam  # noqa: E402
from benchmarks import f1_sums as sums  # noqa: E402


def sign_test(won: int, lost: int) -> float:
    """One-sided exact McNemar test."""
    n = won + lost
    return sum(comb(n, k) for k in range(won, n + 1)) / 2**n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlu", type=Path, required=True)
    ap.add_argument("--half", choices=("dev", "test"), default="dev")
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--sums", type=int, default=40, help="word problems per language")
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    a = ap.parse_args()
    facts = exam.pick([r for r in exam.load(a.mmlu) if exam.open_question(r)], a.half, a.per_cell) if a.per_cell else []
    pool = [r for r in sums.problems(a.mmlu) if r["half"] == a.half]
    problems = [r for lang in ("kk", "ru") for r in [p for p in pool if p["lang"] == lang][: a.sums]]
    out = []
    with a.out.open("w", encoding="utf-8") as f:
        for kind, r in [*(("fact", r) for r in facts), *(("sum", r) for r in problems)]:
            t0 = time.time()
            body = json.dumps({"messages": [{"role": "user", "content": r["q"]}]}).encode()
            raw = urllib.request.urlopen(urllib.request.Request(a.url + "/chat", body, {"Content-Type": "application/json"}), timeout=600).read().decode()
            own, last = raw.split("\x1f")[0].split("\r")[-1], raw.split("\r")[-1].split("\x1e")[0]
            row = {"id": r["id"], "kind": kind, "lang": r["lang"], "subject": r.get("subject", "Math"), "checked": "\x1f" in raw, "unconfirmed": raw.endswith("\x1e"),
                   "own": exam.right(r, own) if kind == "fact" else sums.right(str(r["gold"]), own),
                   "ok": exam.right(r, last) if kind == "fact" else sums.right(str(r["gold"]), last), "s": round(time.time() - t0, 1)}  # fmt: skip
            out.append(row)
            f.write(json.dumps({**row, "q": r["q"], "raw": raw}, ensure_ascii=False) + "\n")
            f.flush()
    if a.scores:
        a.scores.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    for kind in ("fact", "sum"):
        for name, rows in {"all": out, **{g: [r for r in out if g in (r["lang"], r["subject"])] for g in ("kk", "ru", *exam.SUBJECTS)}}.items():
            if part := [r for r in rows if r["kind"] == kind]:
                won, lost = sum(r["ok"] and not r["own"] for r in part), sum(r["own"] and not r["ok"] for r in part)
                print(kind, name, len(part), "own", sum(r["own"] for r in part), "final", sum(r["ok"] for r in part), "won", won, "lost", lost,
                      f"p={sign_test(won, lost):.2g}", "checked", sum(r["checked"] for r in part), "median s", sorted(r["s"] for r in part)[len(part) // 2])  # fmt: skip


if __name__ == "__main__":
    main()
