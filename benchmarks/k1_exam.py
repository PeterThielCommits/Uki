"""K1 · the reader LoRA against the base model on the second, reading answer (KazMMLU, CC-BY-NC-4.0: only ids and scores go to git).

Usage: python benchmarks/k1_exam.py --mmlu DIR --dbs FOLDER --half dev --facts 20 --years 20 --skip seen.txt --out x.jsonl
llama-server runs with the LoRAs loaded: `--lora-init-without-apply --lora a.gguf,b.gguf`. Everything but the reading is
F1's rule: the draft, its confidence, the four passages, and the draft kept when the answer is about the passages.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/assistant")]
from assistant import PASSAGES, SURE, confidence  # noqa: E402
from knowledge import Knowledge  # noqa: E402
from prompt import language, says_not_found, system_prompt, with_reference  # noqa: E402

from benchmarks import f1_exam as exam  # noqa: E402
from benchmarks.f1_final import sign_test  # noqa: E402
from benchmarks.f2_exam import facts, pick, questions, right  # noqa: E402


def say(url: str, question: str, text: str, loras: int, on: int | None) -> tuple[str, float]:
    body: dict[str, Any] = {"messages": [{"role": "system", "content": system_prompt(question)}, {"role": "user", "content": text}], "temperature": 0,
                            "max_tokens": 300, "logprobs": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
                            "lora": [{"id": i, "scale": float(i == on)} for i in range(loras)]}  # fmt: skip
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    choice = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]
    return str(choice["message"]["content"]), confidence([(t["token"], t["logprob"]) for t in choice["logprobs"]["content"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlu", type=Path, required=True)
    ap.add_argument("--dbs", type=Path, required=True)
    ap.add_argument("--half", choices=("dev", "test"), default="dev")
    ap.add_argument("--facts", type=int, default=20)
    ap.add_argument("--years", type=int, default=20)
    ap.add_argument("--skip", type=Path, help="ids already used, one per line")
    ap.add_argument("--loras", nargs="+", default=["reader_80", "reader_160"], help="names in the order of the engine")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seen = frozenset(a.skip.read_text().split()) if a.skip else frozenset()
    rows = [*facts(a.mmlu, a.half, a.facts, seen), *pick(questions(a.mmlu), a.half, a.years, seen)]
    books = {lang: Knowledge(a.dbs / f"wiki-{lang}.db") for lang in ("kk", "ru")}

    def one(r: dict[str, Any]) -> dict[str, Any]:
        q, lang, n = str(r["q"]), str(r["lang"]), len(a.loras)
        draft, sure = say(a.url, q, q, n, None)
        answers = dict.fromkeys(("own", "base", *a.loras), draft)
        found = books[lang].reference(q, draft, lang, PASSAGES) if sure < SURE else []
        if found:
            text = with_reference(q, [(p.title, p.text) for p in found], (language(q) or lang) == "kk")
            for name, on in (("base", None), *((x, i) for i, x in enumerate(a.loras))):
                got = say(a.url, q, text, n, on)[0]
                answers[name] = draft if says_not_found(got) else got
        good = {k: right(str(r["gold"]), v) if "gold" in r else exam.right(r, v) for k, v in answers.items()}
        return {"id": r["id"], "kind": "year" if "gold" in r else "fact", "lang": lang, "checked": bool(found), **good, "q": q, "answers": answers}

    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(one, rows))
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    for name in ("all", "fact", "year", "kk", "ru"):
        part = [r for r in out if name in ("all", r["kind"], r["lang"])]
        line = [f"{k}={sum(r[k] for r in part)}" for k in ("checked", "own", "base", *a.loras)]
        for x in a.loras:
            won, lost = sum(r[x] and not r["base"] for r in part), sum(r["base"] and not r[x] for r in part)
            line.append(f"| {x} won {won} lost {lost} p={sign_test(won, lost):.2g}")
        print(name, len(part), *line, flush=True)


if __name__ == "__main__":
    main()
