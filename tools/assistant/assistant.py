# /// script
# requires-python = ">=3.12"
# dependencies = ["msvc-runtime; sys_platform == 'win32'"]
# ///
"""Uki assistant: a local browser chat that answers in Kazakh and Russian, on this computer, offline after the download.

Run `uv run assistant.py` (Windows: start.bat). It downloads the llama.cpp server and the model, both pinned by SHA-256, and
starts them on 127.0.0.1. Why this model: docs/ml/REPORTS/C1.md in the Uki repository.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from knowledge import Knowledge, Passage
from prompt import (
    YEAR,
    answer_language,
    asks_when,
    says_not_found,
    search_text,
    step_by_step,
    system_prompt,
    wants_json,
    wants_reference,
    wants_steps,
    with_reference,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NAME, BIG_NAME = "Qwen3.5-4B-Kazakh", "Qwen3.5-9B-Kazakh"
MODEL = (
    "https://huggingface.co/mradermacher/Qwen3.5-4B-Kazakh-GGUF/resolve/03eeadac237ee4820452b391bb5d703c06ec7fb1/Qwen3.5-4B-Kazakh.Q4_K_M.gguf",
    "030f1b64626669010f6bc0c3f0947c55d7305f94b909ae3e00308cf533855fef",
)
BIG = (
    "https://huggingface.co/mradermacher/Qwen3.5-9B-Kazakh-GGUF/resolve/b68107190e1e995f4d2576bccd8b4b1e27805956/Qwen3.5-9B-Kazakh.Q4_K_M.gguf",
    "4e3ca9f6cb59d9ffb00d0301ae5dd59e47ee2a818153a7d5caa76c74f02021e2",
)
MEANING = (  # multilingual-e5-base (Microsoft, MIT): finds the sentences of the reference that answer the question
    "https://huggingface.co/yixuan-chia/multilingual-e5-base-gguf/resolve/8a6f6cb284d54c798cc364ba497c976fbb8fe6bc/multilingual-e5-base-Q8_0.gguf",
    "1629184be879a108e16cceef62f7a0fedfff4eefb81cd734d646f8f404b85cdc",
)
BUILD = "b13683"
ENGINES = {
    "win": ("win-cpu-x64.zip", "ccda6033fdd95d62093ff3239e4ffc5edaf4eb08691e7457c2bc840f85c8e545"),
    "win-gpu": ("win-vulkan-x64.zip", "1ead5466700663b7229ec90b5634e68352a88eb206726462352778610ce95f3a"),
    "mac": ("macos-arm64.tar.gz", "6883f442716abeedd0aedb4cf896a27d2ac20d01a5c0b2acd3bfa02104e240c7"),
    "linux": ("ubuntu-x64.tar.gz", "1281913e3e54566a8bb2f2bea9303f9554cabe8139c88d84626abd00757f29c3"),
}
MANNERS = {"p00": "Русская манера", "p03": "Қазақша мәнер"}  # adapters/{id}@{strength}.gguf
OWN_LANGUAGE = {"p00": "ru", "p03": "kk"}  # in the other language the manner cost facts (docs/ml/REPORTS/T3.md): plain answers there
LOOP = re.compile(r"(.{2,80}?)\1{4,}$", re.DOTALL)
CONTEXT, MAX_NEW, HISTORY, HISTORY_CHARS = 8192, 600, 10, 8000
RESTART, NOTE, CHECKING = "\r", "\x1e", "\x1f"  # to the page: the answer starts over; what follows is the articles used (none: not confirmed); looking up
SURE = -3.0  # log-probability of the first sentence of the model's own answer; below it the answer is checked, docs/ml/REPORTS/F1.md
AGREED = 0.7  # how much of the question a sentence with the same year must cover: docs/ml/REPORTS/F2.md


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, digest: str, path: Path) -> Path:
    """Resumes a broken download; the file gets its real name only after the checksum matched."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, 21):
        have = part.stat().st_size if part.exists() else 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and getattr(r, "status", None) != 206:
                    have = 0
                total = have + int(r.headers["Content-Length"])
                if shutil.disk_usage(path.parent).free < total - have + 200_000_000:
                    raise SystemExit(f"Мало места на диске: нужно ещё {(total - have) / 1e9:.1f} ГБ.")
                with part.open("ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        print(f"\r  {path.name}: {have / 1e9:.2f} из {total / 1e9:.2f} ГБ ({100 * have // total} %)", end="", flush=True)
            if have == total:
                break
        except urllib.error.HTTPError as e:
            if e.code != 416:  # 416: the part is already complete
                raise SystemExit(f"\nНе удалось скачать {path.name}: {e}") from None
            break
        except OSError as e:
            print(f"\n  связь прервалась ({e}), продолжаю, попытка {attempt}", flush=True)
            time.sleep(min(attempt, 5))
    print("\n  проверяю файл...", flush=True)
    if not part.exists() or sha256(part) != digest:
        part.unlink(missing_ok=True)
        raise SystemExit(f"{path.name}: файл скачался с ошибкой и удалён. Запустите ещё раз.")
    part.replace(path)
    return path


def engine(gpu: bool) -> Path:
    system, machine = platform.system(), platform.machine().lower()
    kind = {("Windows", "amd64"): "win", ("Darwin", "arm64"): "mac", ("Linux", "x86_64"): "linux"}.get((system, machine))
    if kind is None:
        raise SystemExit(f"Эта система не поддерживается: {system} {machine}. Нужны Windows x64, Linux x64 или Mac с чипом Apple.")
    name, digest = ENGINES["win-gpu" if gpu and kind == "win" else kind]
    folder, exe = DATA / f"llama-{BUILD}-{name.split('.')[0]}", "llama-server.exe" if kind == "win" else "llama-server"
    if not folder.exists():
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-{name}"
        archive, tmp = download(url, digest, DATA / name), folder.with_name(folder.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        else:
            with tarfile.open(archive) as t:
                t.extractall(tmp, filter="data")
        tmp.replace(folder)
        archive.unlink()
    server = next(folder.rglob(exe))
    if kind == "win":  # the C++ runtime, for computers where it is not installed
        for dll in Path(sys.prefix).rglob("*140*.dll"):
            if not (server.parent / dll.name).exists():
                shutil.copy2(dll, server.parent)
    return server


def reference_file(folder: Path, lang: str) -> Path | None:
    """The reference of a language; one that came in two parts is put together first (the SQLite header knows the full size)."""
    path, parts = folder / f"wiki-{lang}.db", [folder / f"wiki-{lang}.db.{n}" for n in (1, 2)]
    if not path.exists() and any(p.exists() for p in parts):
        if missing := [p.name for p in parts if not p.exists()]:
            print(f"Справочник не собран: нет файла {missing[0]}.")
            return None
        with parts[0].open("rb") as f:
            head = f.read(32)
        page = int.from_bytes(head[16:18], "big")
        if int.from_bytes(head[28:32], "big") * (65536 if page == 1 else page) != sum(p.stat().st_size for p in parts):
            print(f"Справочник не собран: части {path.name} повреждены, распакуйте их заново.")
            return None
        print(f"Собираю {path.name} из двух частей…", flush=True)
        whole = path.with_suffix(".tmp")
        with whole.open("wb") as out:
            for part in parts:
                with part.open("rb") as f:
                    shutil.copyfileobj(f, out, 1 << 20)
        whole.replace(path)
        for part in parts:
            part.unlink()
    return path if path.exists() else None


def manners(folder: Path) -> dict[str, tuple[Path, float]]:
    """Persona adapters next to this script: `p03@0.75.gguf` is persona p03 at the strength it was accepted at."""
    found = {}
    for path in sorted(folder.glob("*@*.gguf")):
        pid, _, strength = path.stem.partition("@")
        found[pid] = (path, float(strength))
    return found


def without_loop(text: str) -> str:
    """The text with one copy left of what the model repeats at its end: five copies in a row, at least 60 characters."""
    found = LOOP.search(text, max(0, len(text) - 480))
    return text[: found.end(1)].rstrip() if found and len(found.group()) >= 60 else text


def confidence(tokens: list[tuple[str, float]]) -> float:
    """Log-probability of the first sentence: how sure the model is of its own answer."""
    total = 0.0
    for i, (token, logprob) in enumerate(tokens):
        total += logprob
        if i > 2 and re.search(r"[.!?]\s*$", token):
            break
    return total


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Meaning:
    """How alike a question and sentences are, by a small embedding model in a second engine."""

    def __init__(self, server: Path, model: Path, log: Any) -> None:
        self.url = f"http://127.0.0.1:{(port := free_port())}"
        cmd = [str(server), "-m", str(model), "--embeddings", "--pooling", "mean", "-c", "4096", "-b", "1024", "-ub", "1024", "-np", "2",
               "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(port)]  # fmt: skip
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=log, cwd=server.parent)

    def __call__(self, questions: list[str], sentences: list[str]) -> list[float]:
        """No likeness at all when the engine does not answer: the words alone then decide."""
        text = [f"query: {q[:600]}" for q in questions] + [f"passage: {s[:1000]}" for s in sentences]
        req = urllib.request.Request(self.url + "/v1/embeddings", json.dumps({"input": text}).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                rows = [d["embedding"] for d in sorted(json.load(r)["data"], key=lambda d: d["index"])]
        except (OSError, KeyError, ValueError):
            return []
        rows = [[x / (math.hypot(*v) or 1.0) for x in v] for v in rows]
        return [sum(sum(a * b for a, b in zip(q, v, strict=True)) for q in rows[: len(questions)]) for v in rows[len(questions) :]]


class Assistant:
    def __init__(self, gpu: bool, big: bool = False) -> None:
        self.name = BIG_NAME if big else NAME
        server, model = engine(gpu), download(*BIG, DATA / "model-9b.gguf") if big else download(*MODEL, DATA / "model.gguf")
        self.manners = {} if big else manners(HERE / "adapters")  # the adapters fit the 4B model only
        self.knowledge = {lang: Knowledge(path) for lang in ("kk", "ru") if (path := reference_file(HERE, lang))}
        self.url, self.log = f"http://127.0.0.1:{(port := free_port())}", (DATA / "server.log").open("w", encoding="utf-8")
        cmd = [str(server), "-m", str(model), "-c", str(CONTEXT), "-np", "1", "--jinja", "--reasoning-budget", "0", "--cache-ram", "256",
               "--host", "127.0.0.1", "--port", str(port), *(["-ngl", "99"] if gpu else []),
               *(["--lora-init-without-apply", "--lora", ",".join(str(p) for p, _ in self.manners.values())] if self.manners else [])]  # fmt: skip
        print("Загружаю модель в память...", flush=True)
        self.meaning = Meaning(server, download(*MEANING, DATA / "meaning.gguf"), self.log) if self.knowledge else None
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=self.log, cwd=server.parent)
        try:
            for _ in range(600):
                if self.proc.poll() is not None:
                    raise SystemExit(f"Модель не запустилась. Закройте лишние программы: нужно около {10 if big else 6} ГБ памяти. Подробности: {self.log.name}")
                with contextlib.suppress(OSError):
                    urllib.request.urlopen(self.url + "/health", timeout=2).close()
                    break
                time.sleep(0.5)
            else:
                raise SystemExit(f"Модель не ответила за 5 минут. Подробности: {self.log.name}")
            for hello in ("Привет", "Сәлем"):  # the instructions are read once here and not before the first answer
                for _ in self.stream([{"role": "user", "content": hello}], 1):
                    pass
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for proc in (self.proc, *([self.meaning.proc] if self.meaning else [])):
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(10)
        self.log.close()

    def look_up(self, messages: list[dict[str, str]], draft: str) -> list[Passage]:
        """What the offline Wikipedia has on the last question."""
        asked = [m["content"] for m in messages if m["role"] == "user"]
        question = search_text(asked[-1], asked[-2] if len(asked) > 1 else "")
        lang = answer_language(asked[-1], " ".join(asked[:-1]))
        if lang not in self.knowledge:
            return []
        dated = asks_when(asked[-1]) and (YEAR.search(draft) or says_not_found(draft))
        return self.knowledge[lang].sentences(question, draft, lang, bool(dated), self.meaning)

    def body(self, messages: list[dict[str, str]], max_new: int, manner: str = "", found: Sequence[Passage] = ()) -> dict[str, Any]:
        kept: list[dict[str, str]] = []
        for m in reversed(messages[-HISTORY:]):
            if kept and sum(len(k["content"]) for k in kept) + len(m["content"]) > HISTORY_CHARS:
                break
            kept.insert(0, m)
        while kept[0]["role"] != "user":
            kept.pop(0)
        previous = " ".join(m["content"] for m in kept[:-1] if m["role"] == "user")
        if OWN_LANGUAGE.get(manner, own := answer_language(kept[-1]["content"], previous)) != own:
            manner = ""
        json_only = wants_json(kept[-1]["content"])
        if json_only:
            manner = ""
        system = {"role": "system", "content": system_prompt(kept[-1]["content"], previous, dt.date.today()).replace(NAME, self.name)}
        kk, last = own == "kk", kept[-1]["content"]
        if found:
            last = with_reference(last, [(p.title, p.text) for p in found], kk)
        elif wants_steps(last):
            last = step_by_step(last, kk)
        kept[-1] = {"role": "user", "content": last}
        return {"messages": [system, *kept], "temperature": 0, "max_tokens": max_new, "stream": True, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
                **({"response_format": {"type": "json_object"}} if json_only else {}),
                "lora": [{"id": i, "scale": s if pid == manner else 0.0} for i, (pid, (_, s)) in enumerate(self.manners.items())]}  # fmt: skip

    def generate(self, body: dict[str, Any], sure: list[tuple[str, float]]) -> Any:
        """Yields text pieces and fills ``sure`` with the words and their log-probabilities."""
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        said = ""
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise OSError(event["error"].get("message", "error"))
                    choice = event["choices"][0] if event.get("choices") else {}
                    sure += [(t["token"], t["logprob"]) for t in (choice.get("logprobs") or {}).get("content") or []]
                    if text := choice.get("delta", {}).get("content"):
                        yield text
                        said += text
                        if (kept := without_loop(said)) != said:
                            yield RESTART + kept
                            return
                    if choice.get("finish_reason") == "length" and body["max_tokens"] > 1:
                        yield " …"

    def stream(self, messages: list[dict[str, str]], max_new: int = MAX_NEW, manner: str = "") -> Any:
        """Yields text pieces; closing the generator closes the connection, which stops the model.

        On a question of fact the model answers by itself first. When its own probabilities say that it is not sure, or it
        names a year in answer to "when", it answers again with what the offline Wikipedia has, and the page puts that answer
        in place of the first one. A year that Wikipedia gives too needs no second answer.
        """
        checked = bool(self.knowledge) and max_new > 1 and wants_reference(messages[-1]["content"])
        sure: list[tuple[str, float]] = []
        draft = ""
        for piece in self.generate(self.body(messages, max_new, manner) | ({"logprobs": True} if checked else {}), sure):
            yield piece
            draft = (draft + piece).split(RESTART)[-1]
        when = asks_when(messages[-1]["content"]) and YEAR.search(draft) is not None
        if not checked or (confidence(sure) >= SURE and not when):
            return
        found, answer = self.look_up(messages, draft), ""
        if when and (agreed := [p for p in found[:4] if p.coverage >= AGREED and YEAR.findall(draft)[0] in YEAR.findall(p.text)]):
            yield NOTE + " · ".join(dict.fromkeys(p.title for p in agreed))
            return
        if found:
            yield CHECKING
            for piece in self.generate(self.body(messages, max_new, manner, found), []):
                yield piece if answer else RESTART + piece
                answer = (answer + piece).split(RESTART)[-1]
        years = set(YEAR.findall(answer)) if when else set()
        named = [p for p in found if years & set(YEAR.findall(p.text))] if years else found  # the articles that say this year
        if not answer or says_not_found(answer) or not named:
            yield f"{RESTART}{draft}{NOTE}"
        else:
            yield NOTE + " · ".join(dict.fromkeys(p.title for p in named))


def handler(bot: Assistant, port: int) -> type[BaseHTTPRequestHandler]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def reply(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.headers.get("Host") not in hosts:
                return self.reply(403, "text/plain", b"forbidden")
            if self.path == "/":
                page = (HERE / "page.html").read_text(encoding="utf-8").replace("{{model}}", f"{bot.name} (ISSAI)")
                return self.reply(200, "text/html; charset=utf-8", page.encode())
            if self.path == "/manners":
                names = [{"id": pid, "name": MANNERS.get(pid, pid)} for pid in bot.manners]
                return self.reply(200, "application/json", json.dumps(names, ensure_ascii=False).encode())
            return self.reply(404, "text/plain", b"not found")

        def do_POST(self) -> None:  # noqa: N802
            # a JSON body cannot be sent cross-site without a preflight, which this server never answers
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self.reply(403, "text/plain", b"forbidden")
            try:
                req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 200_000)))
                messages = [{"role": m["role"], "content": str(m["content"])[:4000]} for m in req["messages"]]
                manner = req.get("manner", "")
                if manner and manner not in bot.manners:
                    raise ValueError("unknown manner")
                if not messages or messages[-1]["role"] != "user" or any(m["role"] not in ("user", "assistant") for m in messages):
                    raise ValueError("bad request")
            except (ValueError, KeyError, TypeError):
                return self.reply(400, "text/plain", b"bad request")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            gen = bot.stream(messages, manner=manner)
            try:
                for piece in gen:
                    try:
                        self.wfile.write(piece.encode())
                        self.wfile.flush()
                    except OSError:  # "Stop" or a closed tab
                        return None
            except OSError as e:
                with contextlib.suppress(OSError):
                    self.wfile.write(f"\n[ошибка модели: {e}]".encode())
            finally:
                gen.close()

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gpu", action="store_true", help="видеокарта через Vulkan (Windows)")
    ap.add_argument("--big", action="store_true", help="модель 9B: точнее, но медленнее, нужно около 10 ГБ свободной памяти")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # the model must not outlive the chat
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), BaseHTTPRequestHandler)
    except OSError:
        raise SystemExit(f"Порт {args.port} занят: чат уже открыт? Закройте прежнее окно или добавьте --port 8900.") from None
    bot = Assistant(args.gpu, args.big)
    try:
        server.RequestHandlerClass = handler(bot, args.port)
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Чат готов: {url}  (остановить: Ctrl+C)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
    finally:
        bot.close()


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
