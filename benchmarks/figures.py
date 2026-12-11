"""Research figures for the README and reports, drawn ONLY from committed runs (reports/<run_id>/metrics.json).

Every figure names its source run_id in its own footer, so a picture never travels without its provenance.
Simulations are labelled [SIMULATION] on the figure itself. PNGs are written without timestamps (byte-stable).
Usage: python benchmarks/figures.py --w4 <replay run> --w4-plain <no-replay run> --hybrid <run_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from uki.lab.runio import write_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
# reference palette (validated light-mode categorical slots 1-3), text inks, recessive grid
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SOURCES = {"pii": "20261210-b8e27fd-9fa4b8", "rag": "20261210-c48a141-ef9cd5", "sim": "20261210-c48a141-2d8bc7",
           "base": "20261210-c48a141-b6ae22", "resilience": "20261211-f6ddc79-88694c",
           "w3": "20261210-kaggle806b40a-61529a"}  # fmt: skip


def load(run_id: str) -> dict[str, Any]:
    return json.loads((ROOT / "reports" / run_id / "metrics.json").read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "svg.hashsalt": "uki",
    })  # fmt: skip


def save(fig: Any, name: str, source: str) -> str:
    fig.text(0.01, -0.04, f"source: reports/{source}", fontsize=7, color=INK2, ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fig_pii() -> str:
    m = load(SOURCES["pii"])
    rows = sorted(m["positive_by_type"].items(), key=lambda kv: kv[0])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for y, (name, v) in enumerate(rows):
        ax.plot([v["ci95_low"], 1.0], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(v["leak_recall"], y, "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.text(0.9805, y, f"{name}  n={v['n']}", va="center", fontsize=8, color=INK)
    ax.set_yticks([])
    ax.set_xlim(0.98, 1.0015)
    ax.set_xlabel("recall секретов: точка — измерено, линия — 95% ДИ Уилсона")
    ax.set_title(f"PII-детектор: найдены все секреты, precision {m['corpus']['precision']:.3f}")
    return save(fig, "pii_recall.png", SOURCES["pii"])


def fig_rag(hybrid_run: str) -> str:
    base = load(SOURCES["rag"])["belebele"]["ablations"]
    hyb = load(hybrid_run)["results"]
    types = ["ru", "ru_translit", "kk", "kk_keyboard", "kk_latin", "kk_translit"]
    arms = [("BM25 без стемминга/свёртки/транслита", base["bare"]["by_type"], GRAY),
            ("BM25 (M7, в продукте)", hyb["bm25"], BLUE), ("гибрид BM25 + e5 (RRF)", hyb["hybrid"], AQUA)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 4))
    x, w = np.arange(len(types)), 0.26
    for i, (label, tab, color) in enumerate(arms):
        r = np.array([tab[t]["recall@5"] for t in types])
        ci = np.array([tab[t]["recall@5_ci95"] for t in types])
        ax.bar(x + (i - 1) * w, r, w - 0.02, color=color, label=label)
        ax.errorbar(x + (i - 1) * w, r, yerr=[r - ci[:, 0], ci[:, 1] - r], fmt="none", ecolor=INK, capsize=2, lw=0.8)
    ax.axhline(0.9, color=INK2, lw=1, ls="--")
    ax.text(len(types) - 0.5, 0.905, "гипотеза PREREG 0,90", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(x, types)
    ax.set_ylim(0.3, 1.13)
    ax.set_ylabel("recall@5 (95% ДИ)")
    ax.set_title("Офлайн-поиск по заметкам: 976 пассажей Belebele RU+KZ, 900 вопросов на тип")
    ax.legend(loc="upper left", fontsize=7.5, ncol=3, columnspacing=1.0, handlelength=1.2)
    return save(fig, "rag_recall.png", f"{SOURCES['rag']} + {hybrid_run}")


def fig_governor_3d() -> str:
    grid = load(SOURCES["sim"])["grid"]
    heats, taus = sorted({g["heat"] for g in grid}), sorted({g["tau"] for g in grid})
    H, T = np.meshgrid(heats, taus, indexing="ij")
    by = {(g["heat"], g["tau"]): g for g in grid}
    gov = np.array([[by[(h, t)]["peak_c"] for t in taus] for h in heats])
    raw = np.array([[by[(h, t)]["peak_c_ungoverned"] for t in taus] for h in heats])
    share = np.array([[by[(h, t)]["token_share_vs_full"] for t in taus] for h in heats])
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(H, np.log2(T), np.minimum(raw, 90.0), color=ORANGE, alpha=0.55, edgecolor="white", lw=0.4)
    ax.plot_surface(H, np.log2(T), gov, color=BLUE, alpha=0.85, edgecolor="white", lw=0.4)
    ax.plot_surface(H, np.log2(T), np.full_like(gov, 46.0), color=GRAY, alpha=0.18)
    ax.set_xlabel("нагрев, °C/мин", fontsize=8)
    ax.set_ylabel("τ охлаждения, мин (log₂)", fontsize=8)
    ax.set_zlabel("пик, °C", fontsize=8)
    ax.set_zlim(25, 90)
    ax.set_yticks(np.log2(taus), [f"{t:g}" for t in taus])
    ax.set_title("Пик температуры: без губернатора (оранж.)\nи с губернатором (синий); 46 °C — критично; обрезано на 90 °C", fontsize=9)
    ax.view_init(elev=22, azim=-128)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(H, np.log2(T), share, cmap="Blues", vmin=0, vmax=1, edgecolor="white", lw=0.4)
    ax2.set_xlabel("нагрев, °C/мин", fontsize=8)
    ax2.set_ylabel("τ, мин (log₂)", fontsize=8)
    ax2.set_zlabel("доля токенов", fontsize=8)
    ax2.set_yticks(np.log2(taus), [f"{t:g}" for t in taus])
    ax2.set_zlim(0, 1)
    ax2.set_title("Цена безопасности: доля обучения\nотносительно ночи без ограничений", fontsize=10)
    ax2.view_init(elev=22, azim=-128)
    fig.suptitle("[SIMULATION] RC-модель телефона под тепловым губернатором — не замер устройств", fontsize=10,
                 color=INK2, y=1.04)  # fmt: skip
    return save(fig, "governor_3d.png", SOURCES["sim"])


def fig_base() -> str:
    m = load(SOURCES["base"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in m["models"]:
        ru, kk, gb = m["ru_acc_norm"][name], m["kz_acc_norm"][name], m["q4_weight_gb_est"][name]
        ax.scatter(ru, kk, s=120 * gb + 30, color=BLUE, alpha=0.75, edgecolor="white", lw=2)
        ax.annotate(f"{name.split('/')[-1]}\n{gb:.2f} ГБ q4", (ru, kk), xytext=(8, -4), textcoords="offset points",
                    fontsize=8, color=INK)  # fmt: skip
    ax.axhline(0.25, color=INK2, lw=1, ls=":")
    ax.text(0.3, 0.252, "случайное угадывание (4 варианта)", fontsize=7, color=INK2)
    ax.set_xlabel("Belebele RU, acc_norm")
    ax.set_ylabel("Belebele KZ, acc_norm")
    ax.set_title("Кандидаты базовой модели: качество и размер (площадь ~ вес q4)")
    ax.set_xlim(0.25, 0.75)
    ax.set_ylim(0.2, 0.34)
    return save(fig, "base_models.png", SOURCES["base"])


def fig_resilience() -> str:
    m = load(SOURCES["resilience"])
    scen = ["cool_room", "hot_room_under_pillow", "weak_charger", "flaky_charger", "short_os_window"]
    ru = ["прохладно", "жарко", "слабая\nзарядка", "выдёргивают\nзарядку", "окно ОС\n1,5 ч"]
    panels = [("completed", "ночей дошло до Guard (из 30)"), ("thermal_aborts", "срывов из-за перегрева"),
              ("flat_mornings", "утр с зарядом < 40%")]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    x, w = np.arange(len(scen)), 0.38
    for ax, (key, title) in zip(axes, panels, strict=True):
        for i, (arm, color, label) in enumerate((("baseline", GRAY, "фиксированная ночь"),
                                                 ("policy", BLUE, "политика устойчивости"))):  # fmt: skip
            v = np.array([m[f"{s}/{arm}"][key]["mean"] for s in scen])
            e = np.array([m[f"{s}/{arm}"][key]["ci95"] for s in scen])
            ax.bar(x + (i - 0.5) * w, v, w - 0.03, yerr=e, color=color, label=label, capsize=2, ecolor=INK)
        ax.set_xticks(x, ru, fontsize=7)
        ax.set_title(title, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(1, 1.08))
    fig.suptitle("[SIMULATION] устойчивость ночи: 30 ночей × 200 сидов (допущения — в скрипте)",
                 fontsize=10, color=INK2, x=0.3, y=1.06)  # fmt: skip
    return save(fig, "resilience.png", SOURCES["resilience"])


def fig_w4(w4_run: str) -> str:
    m = load(w4_run)
    phases = m["report"]["phases_min"]
    names = [p for p in ("PRECHECK", "INGEST_DELTA", "SCRUB", "DATASET_DELTA", "PLAN", "TRAIN", "GUARD", "DECIDE",
                         "REPORT", "CLEANUP") if p in phases]  # fmt: skip
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    left = 0.0
    for i, p in enumerate(names):
        dur = max(phases[p], 0.02)
        ax.barh(0, dur, left=left, color=BLUE if p in ("TRAIN", "GUARD") else GRAY, edgecolor="white", lw=2)
        if phases[p] > 1:
            ax.text(left + dur / 2, 0, f"{p}\n{phases[p]:.1f} мин", ha="center", va="center", fontsize=8, color="white")
        left += dur
        del i
    ax.set_yticks([])
    ax.set_xlabel("минуты (CPU лаборатории, не телефон)")
    ax.set_title(f"Ночь на {m['model'].split('/')[-1]}: 10 фаз, решение «{m['morning']['decision']}»")
    g = m["guard_by_scale"]
    scales = [x["scale"] for x in g]
    nll = [x["personal_nll_delta"] for x in g]
    se = [x["noise_nll"] for x in g]
    ax2.errorbar(scales, nll, yerr=[1.96 * s for s in se], fmt="o-", color=BLUE, lw=2, ms=8, capsize=3)
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_xlabel("масштаб адаптера")
    ax2.set_ylabel("Δ NLL на личном hold-out (± 1,96 SE)")
    ax2.set_title("Guard: ниже нуля — модель лучше знает стиль владельца")
    return save(fig, "night_real.png", w4_run)


def fig_replay(plain_run: str, replay_run: str) -> str:
    a, b = load(plain_run), load(replay_run)
    ga, gb = a["guard_by_scale"][0], b["guard_by_scale"][0]  # scale 1.0 is the first one tried
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    x, w = np.arange(2), 0.34
    for i, (g, label, color) in enumerate(((ga, "без replay", BLUE), (gb, "replay 20 %", ORANGE))):
        v = [g["sub_deltas_pp"]["ru"], g["sub_deltas_pp"]["kk"]]
        ax.bar(x + (i - 0.5) * w, v, w - 0.03, color=color, label=label, zorder=3)
        for xi, vi in zip(x + (i - 0.5) * w, v, strict=True):
            ax.text(xi, 0.3, f"{vi:+.1f}", ha="center", va="bottom", fontsize=8, color=INK, zorder=4)
    tau = a["tau_sub_pp"]
    ax.axhspan(-tau, 0, color=GRID, lw=0, zorder=1, label=f"допуск Guard −{tau:.1f} п.п.")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ["русский", "казахский"])
    ax.set_ylim(-17, 2)
    ax.set_ylabel("Δ acc_norm к базе, п.п. (масштаб 1,0, n = 40)")
    ax.set_title("Общие навыки после ночи: всё ещё ниже базы")
    ax.legend(loc="lower right", fontsize=8)
    ax2.bar([0, 1], [ga["json_validity"], gb["json_validity"]], 0.5, color=[BLUE, ORANGE])
    for xi, vi in zip((0, 1), (ga["json_validity"], gb["json_validity"]), strict=True):
        ax2.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=9, color=INK)
    ax2.axhline(a["base"]["json"], color=INK2, lw=1, ls="--")
    ax2.text(1.4, a["base"]["json"] + 0.02, "база 0,75", ha="right", fontsize=8, color=INK2)
    ax2.set_xticks([0, 1], ["без replay", "replay 20 %"])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("валидность JSON")
    ax2.set_title("Формат ответа вернулся")
    fig.suptitle("Qwen3-0.6B, одна ночь, решение Guard в обоих случаях: откат", y=1.04, fontsize=11, color=INK)
    return save(fig, "replay.png", f"{plain_run} + {replay_run}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w4", required=True, help="night with replay")
    ap.add_argument("--w4-plain", required=True, help="night without replay")
    ap.add_argument("--hybrid", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    style()
    shas = {"pii_recall.png": fig_pii(), "rag_recall.png": fig_rag(args.hybrid), "governor_3d.png": fig_governor_3d(),
            "base_models.png": fig_base(), "resilience.png": fig_resilience(), "night_real.png": fig_w4(args.w4),
            "replay.png": fig_replay(args.w4_plain, args.w4)}  # fmt: skip
    sources = {**SOURCES, "w4": args.w4, "w4_plain": args.w4_plain, "hybrid": args.hybrid}
    md = "Figures in docs/img, drawn only from these runs:\n\n" + "\n".join(f"- {k}: `{v}`" for k, v in sources.items())
    print(write_run({"suite": "figures", "sources": sources}, {"png_sha256": shas}, md))


if __name__ == "__main__":
    main()
