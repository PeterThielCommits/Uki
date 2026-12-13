"""`uki bench --suite <name> --seed 42`: one command per suite (I-5). Suites live in benchmarks/."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

SUITES = {
    "base-select-tokenization": "m1_tokenization.py",
    "base-select": "m1_quality.py",
    "pii": "m3_pii_eval.py",
    "train-lab": "w3_lab_lora.py",
    "license": "license_audit.py",
    "s2-night-sim": "s2_night_sim.py",
    "gate2-analyze": "gate2_analyze.py",
    "s2-parity": "s2_parity_lab.py",
    "s2-chaos": "s2_chaos_resume_lab.py",
    "s2-soak-dryrun": "s2_soak_dryrun.py",
    "s2-hot-room": "s2_hot_room.py",
    "s2-night-e2e": "s2_night_e2e.py",
    "night-real": "w4_night_real.py",
    "s3-resilience-sim": "s3_resilience_sim.py",
    "gate3-analyze": "gate3_analyze.py",
    "before-after": "w5_before_after.py",
    "rag-hybrid": "m7_rag_hybrid.py",
    "kz-rag": "m8_kz_rag.py",
    "kk-restore": "m9_kk_restore.py",
    "kk-corpus": "k1_kk_corpus.py",
    "kk-cpt": "k2_kk_cpt.py",
    "kk-native": "k3_kk_native_eval.py",
    "kk-tokenizer": "k4_kk_tokenizer.py",
    "s3-phone-emu": "s3_phone_emu.py",
    "s5-adb-probe": "s5_adb_probe.py",
    "real-export": "w6_real_export.py",
    "chat-ingest": "m2_chat_ingest.py",
    "real-chat": "m2_real_chat.py",
    "chat-datasets": "chat_dataset_research.py",
    "chat-lora": "w6_chat_lora.py",
    "style-metric": "s4_style_metric.py",
    "style-cv": "w7_style_cv.py",
}
# cheap, network-free after first cache fill; heavy suites (train-lab, base-select, s2-parity, s2-chaos, night-real,
# before-after, rag-hybrid, kz-rag, s3-phone-emu, chat-datasets, chat-lora, style-cv, real-chat, kk-restore, kk-corpus, kk-cpt, kk-native, kk-tokenizer) are explicit;
# s5-adb-probe needs a real phone on adb
ALL = ("pii", "base-select-tokenization", "license", "s2-night-sim", "gate2-analyze", "s2-soak-dryrun", "s2-hot-room", "s2-night-e2e",
       "s3-resilience-sim", "gate3-analyze", "chat-ingest")
SEEDLESS = frozenset({"license", "s2-night-sim", "gate2-analyze", "s2-soak-dryrun", "s2-hot-room"})  # deterministic scripts without --seed
ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uki")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--suite", default="all", choices=[*SUITES, "all"])
    b.add_argument("--device", default="lab", help="reserved: only the lab device exists (no target devices, Q1)")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    for suite in ALL if args.suite == "all" else (args.suite,):
        script = ROOT / "benchmarks" / SUITES[suite]
        rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest  # `uki bench --suite x -- --flag v`
        argv = [str(script), *rest] if suite in SEEDLESS else [str(script), "--seed", str(args.seed), *rest]
        saved, sys.argv = sys.argv, argv
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                return int(e.code) if isinstance(e.code, int) else 1
        finally:
            sys.argv = saved
    return 0


if __name__ == "__main__":
    sys.exit(main())
