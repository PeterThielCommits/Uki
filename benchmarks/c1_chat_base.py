"""C1 · [LAB] which GGUF base answers simple Kazakh and Russian questions in the local chat (C1-PREREG.md).

Usage: python benchmarks/c1_chat_base.py --server llama-server --model x.gguf --set FINAL --out out.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/assistant"))
from prompt import is_kk, system_prompt  # noqa: E402  (the chat is a stand-alone folder)

Q = tuple[str, tuple[str, ...]]
DEV: tuple[Q, ...] = (
    ("Сен кімсің?", ("uki",)), ("Сенің атың кім?", ("uki",)), ("Кто ты?", ("uki",)), ("Сәлем! Қалайсың?", ("сәлем", "жақсы")),
    ("Қазақстанның астанасы қандай қала?", ("астана",)), ("Екі қосу екі неше болады?", ("4", "төрт")),
    ("Бір аптада неше күн бар?", ("7", "жеті")), ("Абай Құнанбайұлы кім?", ("ақын",)), ("Су неше градуста қайнайды?", ("100", "жүз")),
    ("Столица Казахстана?", ("астана",)), ("Сколько будет 12 умножить на 3?", ("36",)), ("Почему небо голубое? Коротко.", ("рассе",)),
)  # fmt: skip
FINAL: tuple[Q, ...] = (
    ("Сен адамсың ба?", ("жасанды", "емес")), ("Өзің туралы айтшы.", ("uki", "көмекші")), ("Не істей аласың?", ("көмек",)),
    ("Ең үлкен мұхит қайсы?", ("тынық",)), ("Бір жылда неше ай бар?", ("12", "он екі")), ("Бір сағатта неше минут бар?", ("60", "алпыс")),
    ("15-тен 6-ны алса неше болады?", ("9", "тоғыз")), ("7-ні 8-ге көбейтсе неше болады?", ("56", "елу алты")),
    ("Ресейдің астанасы қандай қала?", ("мәскеу",)), ("Жапонияның астанасы қай қала?", ("токио",)),
    ("Қазақстандағы халқы ең көп қала қайсы?", ("алматы",)), ("Қазақстанның ұлттық валютасы қалай аталады?", ("теңге",)),
    ("Қазақстан тәуелсіздігін қай жылы алды?", ("1991",)), ("Күн жүйесіндегі ең үлкен планета қайсы?", ("юпитер",)),
    ("«Абай жолы» романын кім жазды?", ("әуезов", "ауезов")), ("Наурыз мейрамы қай айда тойланады?", ("наурыз",)),
    ("Өрмекшінің неше аяғы бар?", ("8", "сегіз")), ("Адам қандай газбен тыныс алады?", ("оттег",)),
    ("Судың химиялық формуласы қандай?", ("h2o", "h₂o")), ("Дүйсенбіден кейін қай күн келеді?", ("сейсенбі",)),
    ("«Кітап» сөзін орысшаға аудар.", ("книг",)), ("Қардың түсі қандай?", ("ақ",)), ("Ең биік тау шыңы қайсы?", ("эверест", "джомолунгма")),
    ("Айгүлде 5 алма бар еді, 2-еуін берді. Неше алма қалды?", ("3", "үш")), ("Бешбармақ неден жасалады?", ("ет",)),
    ("Балық қайда өмір сүреді?", ("су",)),
    ("Ты человек?", ("нет", "ии", "искусствен")), ("Что ты умеешь?", ("помо", "отвеч")), ("Столица Франции?", ("париж",)),
    ("Кто написал «Войну и мир»?", ("толст",)), ("Сколько минут в часе?", ("60", "шестьдесят")), ("Сколько будет 17 плюс 26?", ("43",)),
    ("Какая планета самая большая в Солнечной системе?", ("юпитер",)), ("В каком году человек впервые полетел в космос?", ("1961",)),
    ("Как сварить рис? Коротко.", ("вод",)), ("Что тяжелее: килограмм ваты или килограмм железа?", ("одинаков", "равн", "одно и то же")),
    ("Переведи на казахский: «спасибо».", ("рахмет", "рақмет")), ("Сколько ног у паука?", ("8", "восемь", "восьм")),
    ("У Маши 10 конфет, она съела 4. Сколько осталось?", ("6", "шесть")), ("Как зовут президента Казахстана?", ("токаев",)),
)  # fmt: skip

# Fresh questions for the finished assistant, written after FINAL was read and the "what can you do" line was added.
CHECK: tuple[Q, ...] = (
    ("ты кто", ("uki",)), ("сен кимсин", ("uki",)), ("Сен не істей аласың?", ("жауап", "көмек", "мәтін")), ("Чем ты можешь помочь?", ("вопрос", "помо")),
    ("Германияның астанасы қандай қала?", ("берлин",)), ("Қазақстанда неше облыс бар?", ("17", "он жеті")),
    ("9-ды 9-ға көбейтсе неше болады?", ("81", "сексен бір")), ("100-ден 37-ні алса неше қалады?", ("63", "алпыс үш")),
    ("Жер Күнді неше күнде айналып шығады?", ("365", "366")), ("«Су» сөзін орысшаға аудар.", ("вода",)),
    ("Ең ұзын өзен қайсы?", ("ніл", "нил", "амазон")), ("Алтынның химиялық таңбасы қандай?", ("au",)),
    ("Ұлы Отан соғысы қай жылы аяқталды?", ("1945",)), ("Жылдың ең суық мезгілі қайсы?", ("қыс",)), ("Бал арасы не жасайды?", ("бал",)),
    ("Маған достыма туған күніне қысқа құттықтау жаз.", ("туған",)), ("Столица Италии?", ("рим",)), ("Сколько будет 144 разделить на 12?", ("12",)),
    ("Кто открыл закон всемирного тяготения?", ("ньютон",)), ("Какой газ растения поглощают при фотосинтезе?", ("углекисл",)),
)  # fmt: skip


def correct(question: str, answer: str, accepted: tuple[str, ...]) -> bool:
    kk = is_kk(question)
    return any(a in answer.lower() for a in accepted) and (is_kk(answer) == kk or len(answer) < 25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--set", choices=("DEV", "FINAL", "CHECK"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    cmd = [a.server, "-m", str(a.model), "-c", "4096", "-np", "1", "-t", "4", "--jinja", "--reasoning-budget", "0", "--port", str(a.port)]
    with a.out.with_suffix(".log").open("w") as log, subprocess.Popen(cmd, stdout=log, stderr=log) as srv:
        try:
            for _ in range(180):
                try:
                    urllib.request.urlopen(url + "/health", timeout=2)
                    break
                except OSError:
                    if srv.poll() is not None:
                        raise SystemExit(f"llama-server exited: see {log.name}") from None
                    time.sleep(1)
            rows = []
            for q, ok in {"DEV": DEV, "FINAL": FINAL, "CHECK": CHECK}[a.set]:
                body = {"messages": [{"role": "system", "content": system_prompt(q)}, {"role": "user", "content": q}], "temperature": 0,
                        "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
                req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                t0 = time.time()
                r = json.load(urllib.request.urlopen(req, timeout=300))
                text = (r["choices"][0]["message"]["content"] or "").strip()
                rows.append({"q": q, "a": text, "ok": correct(q, text, ok), "kk": is_kk(q), "s": round(time.time() - t0, 2),
                             "tok_s": round(r["timings"]["predicted_per_second"], 1), "end": r["choices"][0]["finish_reason"]})  # fmt: skip
            rss = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{srv.pid}/status").read_text())[1]) / 1e6  # type: ignore[index]
        finally:
            srv.terminate()
    res = {"model": a.model.name, "set": a.set, "kk": sum(r["ok"] for r in rows if r["kk"]), "n_kk": sum(r["kk"] for r in rows),
           "all": sum(r["ok"] for r in rows), "n": len(rows), "median_s": statistics.median(r["s"] for r in rows),
           "tok_s": statistics.median(r["tok_s"] for r in rows), "rss_gb": round(rss, 2), "rows": rows}  # fmt: skip
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
