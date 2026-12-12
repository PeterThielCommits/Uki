"""S2 · [LAB] end-to-end night on a synthetic persona: all ten phases on the real modules, CPU, no torch.

1. Device plan: the night on each simulated device profile. Unmeasured profiles never train locally (I-7), so the
   expected mode is `rag_skills_only` (or `companion`).
2. Lab night: `train_local` forced on the numpy reference backend. The reference backend is not a language model,
   so the Guard quality metrics are not measured and the adapter must be rolled back (unmeasured is not a pass).
3. Chaos: the lab night killed once in each phase and resumed; the candidate adapter must be byte-identical to
   the uninterrupted night and the work files must be gone.

`--export-dir DIR` runs the same three checks on a real user's folder (Telegram result.json + documents) instead of
the persona: the owner is read from the export, and the report holds counts and file hashes only.

Nothing here is a device measurement. Usage: python benchmarks/s2_night_e2e.py --seed 42 [--export-dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from uki.devices.plan import NightPlan
from uki.devices.profile import load_profile
from uki.eval.guard import GuardMetrics
from uki.lab.runio import write_run
from uki.runtime.adapters import BaseSpec, LoraSpec
from uki.runtime.night import PHASES
from uki.runtime.pipeline import NightConfig, NightDeps, device_planner, run_night
from uki.runtime.power import PowerSnapshot
from uki.runtime.refbackend import RefBackend, RefConfig
from uki.synth.personas import make_personas
from uki.synth.world import build_world

ROOT = Path(__file__).resolve().parents[1]
OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip
BASE = BaseSpec("Qwen/Qwen3-0.6B", "lab", "lab", "fp64-ref")
LORA = LoraSpec(rank=4, alpha=8.0, targets=("ref",))
FORCED = NightPlan("train_local", "qwen3-0.6b", 512, 0)


def _inbox(persona_idx: int, seed: int, n_messages: int) -> tuple[Any, tuple[tuple[str, bytes], ...]]:
    p = make_personas(24, seed)[persona_idx]
    w = build_world(p, seed=seed, n_messages=n_messages)
    items = [("result.json", json.dumps(w.telegram, ensure_ascii=False).encode())]
    return p, tuple([*items, *((n.name, n.text.encode()) for n in w.notes)])


def _export_inbox(folder: Path) -> tuple[tuple[str, bytes], ...]:
    keep = {".json", ".txt", ".md", ".pdf", ".docx", ".pptx"}
    return tuple((p.name, p.read_bytes()) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in keep)


def _cfg(root: Path, persona: Any, args: argparse.Namespace) -> NightConfig:
    owner = persona.owner_tg_id if persona is not None else None  # a real export names its owner itself
    others = tuple(c.name for c in persona.contacts) if persona is not None else ()
    return NightConfig(root=root, owner_id=owner, other_names=others,
                       salt=b"lab-salt-" * 4, adapter_key=b"lab-key-" * 4, base=BASE, lora=LORA, seed=args.seed,
                       min_tokens=args.min_tokens, train_steps=args.steps, checkpoint_every_s=5.0)  # fmt: skip


def _deps(inbox: Any, planner: Any, on_phase: Any = lambda _n: None) -> NightDeps:
    return NightDeps(inbox=lambda: inbox, power=lambda: OK, planner=planner,
                     backend=lambda _train: RefBackend(RefConfig(seed=7)), backend_name="ref",
                     evaluate=lambda _w, _s, _h: GuardMetrics(0.0), clock=time.time, on_phase=on_phase)  # fmt: skip


def _night(root: Path, cfg_args: argparse.Namespace, persona: Any, deps: NightDeps) -> dict[str, Any]:
    rep = run_night(_cfg(root, persona, cfg_args), deps, "n1")
    morning_path = root / "morning.json"
    morning = json.loads(morning_path.read_text()) if morning_path.exists() else {}
    return {"report": rep, "morning": morning, "work_left": (root / "work").exists()}


def _chaos(args: argparse.Namespace, persona: Any, inbox: Any, tmp: Path, ref_sha: str) -> dict[str, Any]:
    out = {}
    for phase in PHASES:
        fired = {"done": False}

        def crash(name: str, phase: str = phase, fired: dict[str, bool] = fired) -> None:
            if name == phase and not fired["done"]:
                fired["done"] = True
                raise RuntimeError("killed")

        root = tmp / f"chaos-{phase}"
        first = run_night(_cfg(root, persona, args), _deps(inbox, lambda _t: FORCED, crash), "n1")
        second = _night(root, args, persona, _deps(inbox, lambda _t: FORCED, crash))
        out[phase] = {"first_abort": first["abort_reason"], "resumed_complete": second["report"]["completed"] == list(PHASES),
                      "candidate_identical": second["morning"].get("candidate_sha256") == ref_sha,
                      "work_left": second["work_left"]}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--persona", type=int, default=4)
    ap.add_argument("--n-messages", type=int, default=700)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--min-tokens", type=int, default=200)
    ap.add_argument("--export-dir", type=Path, default=None, help="a real user's folder instead of the persona")
    args = ap.parse_args(argv)
    if args.export_dir is not None:
        persona, inbox = None, _export_inbox(args.export_dir)
    else:
        persona, inbox = _inbox(args.persona, args.seed, args.n_messages)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        devices = {}
        for prof in sorted((ROOT / "configs" / "devices").glob("*.yaml")):
            r = _night(tmp / prof.stem, args, persona, _deps(inbox, device_planner(load_profile(prof))))
            devices[prof.stem] = {"mode": r["report"]["mode"], "completed": len(r["report"]["completed"]),
                                  "abort": r["report"]["abort_reason"]}  # fmt: skip
        lab = _night(tmp / "lab", args, persona, _deps(inbox, lambda _t: FORCED))
        chaos = _chaos(args, persona, inbox, tmp, lab["morning"]["candidate_sha256"])
    ok = sum(v["resumed_complete"] and v["candidate_identical"] and not v["work_left"] for v in chaos.values())
    metrics = {"devices": devices, "lab_night": lab, "chaos": chaos, "chaos_ok": f"{ok}/{len(PHASES)}"}
    cfg = {"suite": "s2-night-e2e", "seed": args.seed, "persona": args.persona, "n_messages": args.n_messages,
           "steps": args.steps, "min_tokens": args.min_tokens, "backend": "ref"}  # fmt: skip
    if args.export_dir is not None:  # never the path or any content: hashes of the input files only
        cfg = {**cfg, "persona": None, "n_messages": None, "export_sha256": [hashlib.sha256(d).hexdigest() for _, d in inbox]}
    data = "synthetic persona" if args.export_dir is None else "REAL user export (counts only)"
    md = "\n".join([
        f"[LAB] end-to-end night, {data}, numpy reference backend (not a language model).", "",
        "| device profile | mode | phases completed | abort |", "|---|---|---|---|",
        *(f"| {k} | {v['mode']} | {v['completed']}/10 | {v['abort']} |" for k, v in devices.items()), "",
        f"Lab night (train_local forced): completed {len(lab['report']['completed'])}/10, decision "
        f"{lab['morning'].get('decision')} ({lab['morning'].get('reason')}), counts {json.dumps(lab['report']['counts'], sort_keys=True)}",
        "", f"Chaos (one kill per phase, then resume): {metrics['chaos_ok']} phases resumed to a byte-identical candidate "
        "with the work files removed.",
    ])  # fmt: skip
    print(write_run(cfg, metrics, md))


if __name__ == "__main__":
    main()
