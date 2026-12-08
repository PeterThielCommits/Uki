"""I-1 static check: the ML core must not import networking modules."""

import ast
from pathlib import Path

FORBIDDEN = {"socket", "http", "urllib", "requests", "httpx", "aiohttp", "huggingface_hub", "ftplib", "smtplib"}
CORE = Path(__file__).resolve().parents[2] / "src" / "uki"
LAB_ONLY = {"lab"}  # lab scripts download weights; never shipped to the device


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_core_has_no_network_imports() -> None:
    offenders = []
    for py in CORE.rglob("*.py"):
        if LAB_ONLY & set(py.relative_to(CORE).parts):
            continue
        bad = _imports(py) & FORBIDDEN
        if bad:
            offenders.append(f"{py.relative_to(CORE)}: {sorted(bad)}")
    assert offenders == []
