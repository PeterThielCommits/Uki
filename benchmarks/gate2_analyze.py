"""Gate 2 · analyze measured soak nights (protocol 9.2) under configs/gate2_criteria.yaml.

Usage: python benchmarks/gate2_analyze.py --logs data/soak   # one soak_night.v1 JSON per night
No logs (current state, Q1) => every target device FAIL (not_measured). Synthetic logs are ignored.
With require_signed (shipped), pass --keys path/to/keys.json ({key_id: hex}, kept outside git) — ADR-0015.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from uki.eval.gate2 import gate_verdict, load_criteria, load_keys, load_night, render_md
from uki.lab.runio import write_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=Path("data/soak"))
    ap.add_argument("--criteria", type=Path, default=Path("configs/gate2_criteria.yaml"))
    ap.add_argument("--keys", type=Path, default=None, help="JSON {key_id: hex} of device soak-log keys (not in git)")
    args = ap.parse_args()
    crit = load_criteria(args.criteria)
    files = sorted(args.logs.glob("*.json")) if args.logs.exists() else []
    keys = load_keys(args.keys) if args.keys else None
    v = gate_verdict([load_night(f) for f in files], crit, keys=keys)
    md = render_md(v, crit)
    cfg = {"suite": "gate2/analyze", "criteria": crit.model_dump(), "logs": [f.name for f in files],
           "keys": sorted(keys) if keys else []}  # key ids only, never key material
    print(write_run(cfg, {"verdict": v.verdict, "devices": {d: asdict(r) for d, r in v.devices.items()}}, md))
    print(md)


if __name__ == "__main__":
    main()
