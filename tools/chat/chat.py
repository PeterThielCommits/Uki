# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "transformers>=5,<6", "peft>=0.17", "safetensors>=0.4", "psutil>=5"]
# ///
"""Local browser chat with the persona adapters (T1, T2): Qwen3 + LoRA on this computer, nothing leaves it after the download.

Run `uv run chat.py` (Windows: start.bat). Adapters are the `adapters/*.safetensors` files next to this script; their
strength (LoRA scale) is chosen in the page and starts at the one the Guard accepted (file metadata). Decoding is the app's rule: greedy, repetition penalty 1.15, loop stop.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psutil
import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, TextIteratorStreamer

HERE = Path(__file__).resolve().parent
PENALTY, MAX_NEW, HISTORY = 1.15, 256, 6  # HISTORY: the training window (messages)
NAMES = {"p00": "Русская персона", "p03": "Казахская персона", "p06": "Смешанная персона (ru + kk)"}


def prompt(messages: list[dict[str, str]]) -> str:
    """Qwen3's own format, as in training: the empty think block goes only before the reply being written."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages[-HISTORY:])
    return f"{turns}<|im_start|>assistant\n<think>\n\n</think>\n\n"


def looped(ids: list[int], repeats: int = 4, min_span: int = 32, max_period: int = 64) -> bool:
    """ADR-0041: the tail is one cycle of <= 64 ids, >= 4 copies, >= 32 ids."""
    for p in range(1, max_period + 1):
        k = max(repeats, -(-min_span // p))
        if len(ids) >= p * k and ids[-p * k :] == ids[-p:] * k:
            return True
    return False


class Stop(StoppingCriteria):
    def __init__(self, start: int, cancel: threading.Event) -> None:
        self.start, self.cancel = start, cancel

    def __call__(self, input_ids: Any, scores: Any, **kw: Any) -> Any:
        stop = self.cancel.is_set() or looped(input_ids[0, self.start :].tolist())
        return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)


def matmul_s(dtype: torch.dtype) -> float:
    """Best of three products of the kind a decoding step is made of: one vector, matrices larger than the CPU cache."""
    m, v = torch.ones(8192, 8192, dtype=dtype), torch.ones(1, 8192, dtype=dtype)
    times = []
    for _ in range(4):
        t = time.perf_counter()
        torch.nn.functional.linear(v, m)
        times.append(time.perf_counter() - t)
    return min(times[1:])


def pick_dtype(dev: str, fp32_gb: float, free_gb: float) -> torch.dtype:
    """bfloat16 halves the memory; whether it is also faster depends on the CPU, so it is measured."""
    if dev == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if free_gb < fp32_gb / 2 + 1:
        print(f"Мало свободной памяти: есть {free_gb:.1f} ГБ, нужно около {fp32_gb / 2 + 1:.0f}. Закройте лишние программы.", flush=True)
    if free_gb < fp32_gb + 1.5:
        return torch.bfloat16
    return torch.bfloat16 if matmul_s(torch.bfloat16) < matmul_s(torch.float32) else torch.float32


class Chat:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.info: dict[str, dict[str, Any]] = {}
        files = sorted((HERE / "adapters").glob("*.safetensors"))
        if not files:
            raise SystemExit(f"Нет адаптеров в {HERE / 'adapters'}")
        self.model: Any = None
        for path in files:
            with safe_open(str(path), "pt") as f:
                meta = f.metadata()
            pid = meta["persona"]
            state = {k: v.float() for k, v in load_file(str(path)).items()}
            if self.model is None:
                self.dev = "cuda" if torch.cuda.is_available() else "cpu"
                src = {"revision": meta["revision"]}
                fp32_gb = 4 * float(meta.get("params_m", "752")) / 1000
                dtype = pick_dtype(self.dev, fp32_gb, psutil.virtual_memory().available / 1e9)
                print(f"Загружаю {meta['base_model_id']} ({self.dev}, {str(dtype)[6:]}); первый запуск скачивает модель...", flush=True)
                self.tok = AutoTokenizer.from_pretrained(meta["base_model_id"], **src)
                self.model = AutoModelForCausalLM.from_pretrained(meta["base_model_id"], dtype=dtype, **src).to(self.dev)
                self.base_id = (meta["base_model_id"], meta["revision"])
            if (meta["base_model_id"], meta["revision"]) != self.base_id:
                raise SystemExit(f"{path.name}: другая базовая модель")
            targets = sorted({k.split("base_model.model.", 1)[1].split(".lora_")[0] for k in state})
            cfg = LoraConfig(r=int(meta["rank"]), lora_alpha=int(meta["alpha"]), target_modules=targets, task_type="CAUSAL_LM")
            if self.info:  # the first adapter wraps the model, the next ones join it
                self.model.add_adapter(pid, cfg)
            else:
                self.model = get_peft_model(self.model, cfg, adapter_name=pid)
            named = {k.replace(".default.", f".{pid}."): v for k, v in state.items()}
            if {k for k in self.model.state_dict() if f".{pid}." in k} != set(named):
                raise SystemExit(f"{path.name}: файл адаптера не подходит к модели")
            self.model.load_state_dict(named, strict=False)
            full = int(meta["alpha"]) / int(meta["rank"])  # LoRA scaling at full strength
            self.info[pid] = {"id": pid, "name": NAMES.get(pid, pid), "steps": meta["steps"], "full": full,
                              "base": meta["base_model_id"].split("/")[-1], "guard": meta.get("guard", ""),
                              "strength": float(meta.get("guard_scale", "0.5"))}  # fmt: skip
        self.model.eval()

    def stream(self, who: str, strength: float, messages: list[dict[str, str]]) -> Any:
        """Yields text pieces; closing the generator stops the model."""
        with self.lock:
            ids = self.tok(prompt(messages), return_tensors="pt", add_special_tokens=False).to(self.dev)
            out = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
            cancel, errors = threading.Event(), []
            if who != "base":
                self.model.set_adapter(who)
                for m in self.model.modules():
                    if isinstance(getattr(m, "scaling", None), dict) and who in m.scaling:
                        m.scaling[who] = self.info[who]["full"] * strength
            ctx = self.model.disable_adapter() if who == "base" else contextlib.nullcontext()

            def run() -> None:
                try:
                    with torch.inference_mode():
                        self.model.generate(**ids, do_sample=False, repetition_penalty=PENALTY, max_new_tokens=MAX_NEW,
                                            streamer=out, pad_token_id=self.tok.pad_token_id,
                                            temperature=None, top_p=None, top_k=None,
                                            stopping_criteria=[Stop(ids["input_ids"].shape[1], cancel)])  # fmt: skip
                except Exception as e:  # noqa: BLE001 - shown to the user instead of a hanging answer
                    errors.append(e)
                    out.end()

            with ctx:
                t = threading.Thread(target=run, daemon=True)
                t.start()
                try:
                    yield from out
                    if errors:
                        yield f"\n[ошибка модели: {errors[0]}]"
                finally:
                    cancel.set()
                    t.join()


def handler(chat: Chat, port: int) -> type[BaseHTTPRequestHandler]:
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
                return self.reply(200, "text/html; charset=utf-8", (HERE / "chat.html").read_bytes())
            if self.path == "/models":
                return self.reply(200, "application/json", json.dumps(list(chat.info.values()), ensure_ascii=False).encode())
            return self.reply(404, "text/plain", b"not found")

        def do_POST(self) -> None:  # noqa: N802
            # a JSON body cannot be sent cross-site without a preflight, which this server never answers
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self.reply(403, "text/plain", b"forbidden")
            try:
                req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 200_000)))
                who, strength = req["model"], float(req.get("strength", 0.5))
                messages = [{"role": m["role"], "content": str(m["content"])[:4000]} for m in req["messages"]]
                ok = messages and messages[-1]["role"] == "user" and all(m["role"] in ("user", "assistant") for m in messages)
                if not ok or not 0 <= strength <= 1 or (who != "base" and who not in chat.info):
                    raise ValueError("bad request")
            except (ValueError, KeyError, TypeError):
                return self.reply(400, "text/plain", b"bad request")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            gen = chat.stream(who, strength, messages)
            try:
                for piece in gen:
                    self.wfile.write(piece.encode())
                    self.wfile.flush()
            except ConnectionError:
                pass  # "Stop" or a closed tab
            finally:
                gen.close()

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    chat = Chat()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(chat, args.port))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Чат готов: {url}  (остановить: Ctrl+C)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
