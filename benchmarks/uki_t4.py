"""GitHub runner side of the private T4 trial. No credentials are put in the notebook."""

import base64
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FILES = ("adapter_model.safetensors", "adapter_config.json", "config.json", "metrics.json", "report.md")
ACC = "NvidiaTeslaT4"

BOOT = """
import base64, io, os, sys, subprocess, tarfile, tempfile, pathlib, torch
import shutil
smi = shutil.which("nvidia-smi")
print("UKI_DEVICE_INFO:", "nvidia-device" if pathlib.Path("/dev/nvidia0").exists() else "no-nvidia-device", flush=True)
if smi:
    cards = subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    for card in cards.stdout.splitlines():
        print("UKI_GPU_NAME:", card, flush=True)
print("UKI_DEVICE_INFO:", torch.__version__, torch.cuda.device_count(), flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable on Kaggle")
print("UKI_GPU_NAME:", torch.cuda.get_device_name(0), flush=True)
workspace = pathlib.Path(tempfile.mkdtemp())
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode="r:gz") as bundle:
    bundle.extractall(workspace, filter="data")
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft==0.18.0", "transformers==4.57.6",
                "pydantic>=2.7", "pyyaml", "jsonschema", "scipy", "python-docx", "pypdf"],check=True)
env = dict(os.environ, UKI_DEVICE="cuda", PYTHONHASHSEED="42", UKI_COMMIT=COMMIT,
           PYTHONPATH=str(workspace/"src"), HF_HOME=str(workspace/"hf"))
subprocess.run([sys.executable, "benchmarks/uki_t4_train.py"], cwd=workspace, env=env, timeout=3300, check=True)
"""


def prepare(folder, owner, slug, commit):
    archive = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar.gz",
            commit,
            "--",
            "src/uki/*.py",
            "schemas/*.json",
            "benchmarks/uki_t4_train.py",
            ":(exclude)*.private.*",
        ]
    )
    code = f"PAYLOAD = {base64.b64encode(archive).decode()!r}\nCOMMIT = {commit!r}\n" + BOOT
    notebook = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata={
            "accelerator": "GPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
                "dataSources": [],
            },
            "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
        },
        cells=[dict(cell_type="code", metadata={}, source=[code], outputs=[], execution_count=None)],
    )
    meta = dict(
        id=f"{owner}/{slug}",
        title=slug,
        code_file="uki.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=True,
        machine_shape=ACC,
        dataset_sources=[],
        competition_sources=[],
        kernel_sources=[],
        model_sources=[],
    )
    (folder / "uki.ipynb").write_text(json.dumps(notebook))
    (folder / "kernel-metadata.json").write_text(json.dumps(meta))
    return meta["id"]


def verify(dest, commit):
    hashes = (dest / "SHA256SUMS").read_text().splitlines()
    expected = [f"{hashlib.sha256((dest / name).read_bytes()).hexdigest()}  {name}" for name in FILES]
    if sorted(hashes) != sorted(expected):
        raise ValueError("Checksum mismatch")
    cfg = json.loads((dest / "config.json").read_text())
    data = json.loads((dest / "metrics.json").read_text())
    winner = data["scores"][data["winner"]]
    if cfg["commit"] != commit or not cfg["gpu"] or winner["leaks"] or not winner["steps"]:
        raise ValueError("Invalid result provenance")
    if abs(data["reloaded_test_nll"] - winner["test_nll"]) > 1e-5 or not data["reread"]["summary"]["cards"]:
        raise ValueError("Reload or reread validation failed")


def diagnose(api, ref):
    """Report only exception types, library names and source locations from private notebook logs."""
    quota = api.quota_view().gpu_quota
    progress(f"Detail GPU hours left {(quota.total_time_allowed - quota.time_used).total_seconds() / 3600:.2f}")
    with tempfile.TemporaryDirectory() as directory:
        api.kernels_pull("/".join(ref.split("/")[:2]), directory, metadata=True, quiet=True)
        actual = json.loads((Path(directory) / "kernel-metadata.json").read_text())
        for key in ("is_private", "enable_gpu", "enable_internet", "machine_shape"):
            value = str(actual.get(key))
            if re.fullmatch(r"[a-zA-Z0-9_.-]{0,35}", value):
                progress(f"Detail {key}={value}")
        progress(f"Detail GPU docker={'gpu' in str(actual.get('docker_image')).lower()}")
    status = api.kernels_status(ref)
    message = str(status.failure_message or "")
    with tempfile.TemporaryDirectory() as tmp:
        api.kernels_output(ref, tmp, file_pattern=r"(?!)", quiet=True)
        for log in Path(tmp).glob("*.log"):
            raw = log.read_text()
            try:
                entries = json.loads(raw)
                message += "\n".join(str(item.get("data", "")) for item in entries)
            except (TypeError, ValueError, AttributeError):
                message += raw
    message = re.sub(r"\x1b\[[0-9;]*m", "", message)
    progress(f"Diagnosis: {status.status.name}")
    for device in re.findall(r"UKI_(?:DEVICE_INFO|GPU_NAME): ([a-zA-Z0-9 .+_-]{1,60})", message):
        progress("Detail " + device)
    for match in list(re.finditer(r'File "([^"]+\.py)", line (\d+)', message))[-14:]:
        filename = Path(match[1]).name
        if re.fullmatch(r"[\w.]{1,48}", filename):
            progress(f"Frame {filename}:{match[2]}")
    errors = re.findall(r"\b[A-Za-z]{1,45}(?:Error|Exception)\b", message)
    for error in sorted(set(errors)):
        progress("Exception " + error)
    for name in re.findall(r"(?:No module named |cannot import name )['\"]([a-zA-Z0-9_.]{1,65})['\"]", message):
        progress("Missing dependency " + name)
    for marker in (
        "Expected T4",
        "401",
        "403",
        "429",
        "out of memory",
        "CUDA error",
        "pip install",
        "torchao",
        "unexpected keyword",
        "No matching distribution",
        "not found",
        "No such file",
        "unsupported",
        "Failed to import",
        "HFValidation",
        "Repository Not Found",
        "gated repo",
        "ConnectionError",
        "not available",
        "non-finite",
        "Expected all tensors",
        "Empty data partition",
        "Invalid NLL",
        "No eligible reread",
        "No finite leak-free",
        "Bad adapter",
        "Reload changed",
        "Incomplete export",
    ):
        if marker in message:
            progress("Marker " + marker)


def save_request(directory, ref, notebook_id):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    request = ApiSaveKernelRequest()
    if notebook_id is not None:
        request.id = notebook_id
    request.slug = ref
    request.new_title = ref.split("/")[1]
    request.kernel_type = "notebook"
    request.language = "python"
    request.is_private = True
    request.enable_internet = True
    request.enable_gpu = True
    request.enable_tpu = False
    request.machine_shape = ACC
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.session_timeout_seconds = 3600
    notebook = json.loads((Path(directory) / "uki.ipynb").read_text())
    for cell in notebook["cells"]:
        cell["source"] = "".join(cell["source"])
    request.text = json.dumps(notebook)
    return request


def run():
    from kaggle import api

    commit = os.environ["GITHUB_SHA"]
    slug = f"uki-t4-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    owner = api.get_config_value("username")
    if not owner:
        raise RuntimeError("SDK account unavailable")
    previous = os.environ.get("DIAGNOSE_RUN")
    if previous:
        if not re.fullmatch(r"uki-t4-[0-9]+-[0-9]+", previous):
            raise ValueError("Invalid trial slug")
        diagnose(api, f"{owner}/{previous}")
        return
    quota = api.quota_view().gpu_quota
    if not quota or (quota.total_time_allowed - quota.time_used).total_seconds() < 3600:
        raise SystemExit("Insufficient weekly GPU quota for a bounded one-hour trial.")
    existing = os.environ.get("UKI_NOTEBOOK")
    with tempfile.TemporaryDirectory() as directory:
        ref = prepare(Path(directory), owner, existing or slug, commit)
        if existing:
            if not re.fullmatch(r"uki-t4-[0-9]+-[0-9]+", existing):
                raise ValueError("Invalid notebook slug")
            with tempfile.TemporaryDirectory() as prior:
                api.kernels_pull(ref, prior, metadata=True, quiet=True)
                old = json.loads((Path(prior) / "kernel-metadata.json").read_text())
            if not old["is_private"] or old["id"] != ref or old["kernel_type"] != "notebook":
                raise ValueError("Unexpected existing notebook")
        request = save_request(directory, ref, int(old["id_no"]) if existing else None)
        with api.build_kaggle_client() as client:
            result = client.kernels.kernels_api_client.save_kernel(request)
        if not result or result.error:
            reason = str(getattr(result, "error", "")).lower()
            for term in (
                "quota",
                "accelerator",
                "gpu",
                "permission",
                "verified",
                "phone",
                "limit",
                "version",
                "already",
                "conflict",
                "internet",
                "invalid",
                "draft",
                "docker",
                "machine",
                "timeout",
                "private",
                "retry",
                "running",
            ):
                if term in reason:
                    progress("Detail submission " + term)
            raise SystemExit("Private notebook submission rejected.")
    ref = f"{ref}/{result.version_number}"
    deadline = time.monotonic() + 4800
    failures = 0
    while time.monotonic() < deadline:
        time.sleep(30)
        try:
            status = api.kernels_status(ref).status.name.upper()
            failures = 0
        except Exception:
            failures += 1
            if failures >= 5:
                raise
            continue
        progress(f"Kaggle {status}")
        if status == "COMPLETE":
            break
        if status not in {"QUEUED", "RUNNING", "NEW_SCRIPT"}:
            diagnose(api, ref)
            raise SystemExit("Notebook stopped before completion.")
    else:
        raise SystemExit("Kaggle polling deadline reached.")
    dest = Path("verified")
    dest.mkdir()
    pattern = "^(?:" + "|".join(map(re.escape, (*FILES, "SHA256SUMS"))) + ")$"
    for retry in range(4):
        try:
            api.kernels_output(ref, str(dest), file_pattern=pattern, force=True, quiet=True, page_size=100)
            verify(dest, commit)
            return
        except Exception:
            if retry == 3:
                raise
            time.sleep(15)


def progress(message):
    print(message, file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    # SDK exceptions may contain URLs or credentials. Send only fixed diagnostics to public logs.
    try:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            run()
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", None)
        progress(f"Training workflow failed ({type(error).__name__}, HTTP {code}).")
        sys.exit(1)
