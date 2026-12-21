"""Run a lab command on a Kaggle GPU kernel and fetch its outputs (REST, no kaggle CLI token needed).

Usage:
  python benchmarks/kaggle_run.py push  --slug uki-k1-p0 --cmd "python benchmarks/k1_gpu_sweep.py --persona 0 --out /kaggle/working/k1_p0.jsonl"
  python benchmarks/kaggle_run.py wait  --slug uki-k1-p0
  python benchmarks/kaggle_run.py fetch --slug uki-k1-p0 --dest /tmp/out

The kernel gets the working tree (src, benchmarks, schemas, configs, pyproject.toml) as a base64 tar and its SHA-256, runs
each --cmd with UKI_DEVICE=cuda and PYTHONHASHSEED=42, and leaves logs, results.json and reports/ in /kaggle/working.
Set KAGGLE_API_TOKEN to the raw token and KAGGLE_USERNAME to the notebook owner.
Without a token the sandbox proxy can supply credentials. Kernels are private.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess  # noqa: S404 - fixed argv
import sys
import tarfile
import time
from pathlib import Path

import requests

API = "https://www.kaggle.com/api/v1"
USER = os.environ.get("KAGGLE_USERNAME", "").strip() or "alexkarpos"


def _kernel_request(method: str, action: str, *, timeout: int, **kwargs: object) -> requests.Response:
    """Attach credentials only to Kaggle API calls. Output downloads use separate signed URLs."""
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = requests.request(method, f"{API}/kernels/{action}", headers=headers, timeout=timeout, **kwargs)
    except requests.exceptions.ProxyError:
        sys.exit("Cannot connect through proxy. Check network access to www.kaggle.com.")
    if response.status_code == 401:
        if token:
            sys.exit("Kaggle HTTP 401. Check KAGGLE_API_TOKEN (raw token without Bearer) and its validity.")
        sys.exit("Kaggle HTTP 401. KAGGLE_API_TOKEN is missing. Configure the secret or proxy authentication.")
    return response


INCLUDE = ("src", "benchmarks", "schemas", "configs", "pyproject.toml")
SKIP = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache")

RUNNER = """
import base64, os, subprocess, shutil, pathlib, time, json, io, tarfile, hashlib
OUT = pathlib.Path("/kaggle/working"); ROOT = pathlib.Path("/tmp/uki")
raw = base64.b64decode("{b64}")
CODE = {{"label": "{label}", "archive_sha256": hashlib.sha256(raw).hexdigest()}}
ROOT.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(ROOT, filter="data")
def run(cmd, log, env=None):
    t = time.time()
    with open(OUT / log, "w") as f:
        r = subprocess.run(cmd, shell=True, executable="/bin/bash", cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[{{r.returncode}}] {{time.time()-t:.0f}}s {{cmd}}", flush=True)
    return {{"cmd": cmd, "rc": r.returncode, "wall_s": round(time.time() - t, 1)}}
res = [run("pip uninstall -y -q torchao; pip install -q peft safetensors pydantic jsonschema pyyaml scipy python-docx pypdf", "install.log")]
res.append(run("python -c 'import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name(0))'; nvidia-smi -L; nproc; free -g | head -2", "env.txt"))
env = dict(os.environ, PYTHONPATH="/tmp/uki/src:/tmp/uki", HF_HOME="/tmp/hf", PYTHONHASHSEED="42", UKI_DEVICE="cuda")
for i, c in enumerate({cmds!r}):
    res.append(run("set -o pipefail; " + c, f"cmd{{i}}.log", env))
    if (ROOT / "reports").exists():
        shutil.copytree(ROOT / "reports", OUT / "reports", dirs_exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({{"code": CODE, "steps": res}}, indent=1))
print(json.dumps(res))
"""


def pack(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in INCLUDE:
            path = root / name
            if not path.exists():
                continue
            tar.add(path, arcname=name, filter=lambda ti: None if any(s in ti.name for s in SKIP) else ti)
    return buf.getvalue()


def push(slug: str, cmds: list[str], label: str, gpu: bool, root: Path) -> None:
    raw = pack(root)
    text = RUNNER.format(b64=base64.b64encode(raw).decode(), label=label, cmds=cmds)
    body = {"slug": f"{USER}/{slug}", "newTitle": slug, "text": text, "language": "python", "kernelType": "script",
            "isPrivate": True, "enableGpu": gpu, "enableTpu": False, "enableInternet": True, "datasetDataSources": [],
            "competitionDataSources": [], "kernelDataSources": [], "modelDataSources": [], "categoryIds": []}  # fmt: skip
    if gpu:
        body["machineShape"] = "NvidiaTeslaT4"
    r = _kernel_request("POST", "push", json=body, timeout=120)
    r.raise_for_status()
    d = r.json()
    if d.get("error"):
        sys.exit(f"push failed: {d['error']}")
    print(f"pushed {slug} v{d['versionNumber']} ({len(raw) / 1e3:.0f} kB archive) {d['url']}")


def status(slug: str, tries: int = 6) -> str:
    """Kernel status; a 429/5xx from the API is retried with a growing pause (polling too fast is the usual cause)."""
    for i in range(tries):
        r = _kernel_request("GET", "status", params={"userName": USER, "kernelSlug": slug}, timeout=60)
        if r.status_code in (429, 500, 502, 503) and i < tries - 1:
            time.sleep(20 * (i + 1))
            continue
        r.raise_for_status()
        return str(r.json()["status"]).lower()
    raise RuntimeError("unreachable")


def wait(slug: str, every: int, limit: int) -> str:
    t0 = time.time()
    while time.time() - t0 < limit:
        s = status(slug)
        if s in ("complete", "error", "cancelacknowledged", "cancelrequested"):
            return s
        time.sleep(every)
    return "timeout"


def fetch(slug: str, dest: Path) -> list[str]:
    r = _kernel_request("GET", "output", params={"userName": USER, "kernelSlug": slug}, timeout=120)
    r.raise_for_status()
    d = r.json()
    dest.mkdir(parents=True, exist_ok=True)
    log = json.loads(d.get("logNullable") or d.get("log") or "[]")
    (dest / "kernel.log").write_text("".join(x["data"] for x in log), encoding="utf-8")
    got = []
    for f in d.get("files", []):
        name, url = f["fileName"], f["url"]
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            out.write_bytes(resp.content)
        got.append(name)
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("push", "status", "wait", "fetch"))
    ap.add_argument("--slug", required=True)
    ap.add_argument("--cmd", action="append", default=[])
    ap.add_argument("--label", default="")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dest", type=Path, default=Path("/tmp/kaggle_out"))
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--limit", type=int, default=6 * 3600)
    a = ap.parse_args()
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )  # noqa: S603, S607
    if a.action == "push":
        label = (
            a.label
            or subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=root
            ).stdout.strip()
            + "+worktree"
        )  # noqa: S603, S607
        push(a.slug, a.cmd, label, not a.cpu, root)
    elif a.action == "status":
        print(status(a.slug))
    elif a.action == "wait":
        print(wait(a.slug, a.every, a.limit))
    else:
        print(json.dumps(fetch(a.slug, a.dest)))


if __name__ == "__main__":
    main()
