"""Figures of the messenger-chat research, drawn ONLY from committed runs (reports/<run_id>/metrics.json).

pandas shapes the tables, seaborn draws the heat map, scipy supplies the reference test statistics that the research
run already stored; every PNG names its source run_id in its footer (the shared style of benchmarks/figures.py).
Usage: python benchmarks/chat_figures.py --research <run_id> --ingest <run_id> --lora <run_id>
"""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from figures import AQUA, BLUE, GRAY, INK, INK2, ORANGE, load, save, style  # noqa: E402

from uki.lab.runio import write_run  # noqa: E402

REASON_RU = {"deleted": "удалено модератором", "not_reviewed": "без проверки", "review_rejected": "не прошло проверку",
             "tree_rejected": "диалог остановлен", "spam": "спам", "fails_task": "не по задаче", "lang_mismatch": "не тот язык (метка)",
             "unsafe": "неуместно / опасно", "toxic": "токсично", "pii_label": "PII (метка)", "low_quality": "низкое качество",
             "langid_not_ru": "не русский (наш langid)", "pii_detected": "секрет (наш детектор)", "length": "длина",
             "duplicate": "дубликат"}  # fmt: skip
FORMAT_RU = {"android_ru": "Android · ru", "android_en_us": "Android · en-US", "ios_ru": "iOS · ru", "ios_en_us": "iOS · en-US"}
ARM_RU = {"clean": "чистые", "unfiltered": "без фильтра", "rejected": "отбракованные"}
ARM_COLOR = {"clean": BLUE, "unfiltered": ORANGE, "rejected": AQUA}


def fig_funnel(run: str) -> str:
    r = load(run)["oasst2"]["ru"]
    df = pd.DataFrame({"reason": list(r["reasons_any"]), "n": list(r["reasons_any"].values())})
    df = df[df.n > 0].sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(df))
    ax.barh(y, df.n, height=0.62, color=ORANGE)
    for yi, n in zip(y, df.n, strict=True):
        ax.text(n + 8, yi, f"{n}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [REASON_RU[k] for k in df.reason], fontsize=8.5)
    ax.set_xlabel("сообщений, на которых сработало правило (одно сообщение может нарушать несколько)")
    ax.set_title(f"oasst2, русский: {r['messages']} сообщений → чистых {r['clean']} ({100 * r['clean_rate']:.1f}%), "
                 f"диалогов {r['threads_clean']}", fontsize=10.5)  # fmt: skip
    ax.grid(axis="y", visible=False)
    return save(fig, "chat_funnel.png", run)


def fig_quality(run: str) -> str:
    d = load(run)["oasst2"]["ru"]["distributions"]
    names = [("helpfulness", "полезность"), ("quality", "качество"), ("toxicity", "токсичность"), ("creativity", "креативность")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    mids = np.arange(0.05, 1.0, 0.1)  # the run stores 20 bins of 0.05; pairs are summed: crowd means are coarse
    for ax, (key, title) in zip(axes, names, strict=True):
        v = d[key]
        for grp, color, lab in (("clean", BLUE, "чистые"), ("rejected", ORANGE, "отбракованные")):
            h = np.array(v[f"hist_{grp}"], dtype=float).reshape(10, 2).sum(axis=1)
            ax.plot(mids, h / h.sum(), color=color, lw=2, marker="o", ms=4, label=f"{lab}, n={v[f'n_{grp}']}")
        pv = v["mannwhitney_p"]
        ax.set_title(f"{title}\nδ Клиффа {v['cliffs_delta']:+.2f}, p {'< 1e-300' if pv == 0 else f'= {pv:.0e}'}", fontsize=9)
        ax.set_xlabel("средняя оценка разметчиков", fontsize=8)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("доля сообщений")
    axes[2].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Метки разметчиков oasst2 (ru): чистые и отбракованные сообщения, тест Манна–Уитни. "
                 "«Качество» входит в правила отбора, «полезность» и «креативность» — нет", fontsize=9.5, y=1.1)  # fmt: skip
    return save(fig, "chat_quality.png", run)


def fig_lengths(run: str) -> str:
    m = load(run)
    r, dia = m["oasst2"]["ru"], m["dialogues_ru_audit"]
    bins = np.array(r["log10_len_bins"])
    mids = (bins[:-1] + bins[1:]) / 2
    series = [("clean_prompter", "oasst2: вопросы людей (чистые)", BLUE, "-"), ("clean_assistant", "oasst2: ответы (чистые)", ORANGE, "-"),
              ("rejected_assistant", "oasst2: ответы (отбракованные)", ORANGE, ":"), ("dialogues", "Den4ikAI: ответы", AQUA, "-")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for key, lab, color, ls in series:
        h = np.array(dia["answer_log10_len_hist"] if key == "dialogues" else r["log10_len_hist"][key], dtype=float)
        ax.plot(mids, h / h.sum(), color=color, lw=2, ls=ls, label=lab, drawstyle="steps-mid")
    ax.set_xticks([0, 1, 2, 3, 4], ["1", "10", "100", "1 000", "10 000"])
    ax.set_xlabel("длина сообщения, символов (логарифмическая шкала)")
    ax.set_ylabel("доля сообщений")
    med = r["len_median_chars"]
    ax.set_title(f"Длины: медиана вопроса {med['clean_prompter']:.0f}, ответа {med['clean_assistant']:.0f} символов; "
                 f"Den4ikAI {dia['answer_len_median_chars']:.0f}", fontsize=10.5)  # fmt: skip
    ax.legend(fontsize=8, loc="upper right")
    return save(fig, "chat_lengths.png", run)


def fig_activity(run: str) -> str:
    heat = pd.DataFrame(load(run)["oasst2"]["ru"]["created_weekday_hour_utc"], index=["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    sns.heatmap(heat, cmap="Blues", linewidths=1, linecolor="white", cbar_kws={"label": "сообщений", "shrink": 0.8}, ax=ax)
    ax.set_xlabel("час, UTC")
    ax.set_ylabel("")
    ax.set_title("Когда писали чистые русские сообщения oasst2 (UTC; Москва = UTC+3)", fontsize=10.5)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    return save(fig, "chat_activity.png", run)


def fig_candidates(run: str) -> str:
    m = load(run)
    r, dia = m["oasst2"]["ru"], m["dialogues_ru_audit"]
    n = r["messages"]
    rows = [("повтор того же текста\n(oasst2: сообщение;\nDen4ikAI: ответ)", r["reasons_any"]["duplicate"] / n, dia["dup_answer_rate"]),
            ("ответ не по делу\n(oasst2: «не по задаче»;\nDen4ikAI: relevance = 0)", r["reasons_any"]["fails_task"] / n, dia["irrelevant"]["rate"]),
            ("секрет (наш детектор)", r["reasons_any"]["pii_detected"] / n, dia["secret_detected"]["rate"]),
            ("не русский (наш langid)", r["reasons_any"]["langid_not_ru"] / n, dia["answer_not_ru"]["rate"])]  # fmt: skip
    df = pd.DataFrame(rows, columns=["problem", "oasst2", "dialogues"])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(df))
    ax.barh(y + 0.19, df.oasst2, 0.36, color=BLUE, label="oasst2 ru (до очистки)")
    ax.barh(y - 0.19, df.dialogues, 0.36, color=AQUA, label="Den4ikAI/russian_dialogues")
    for yi, a, b in zip(y, df.oasst2, df.dialogues, strict=True):
        ax.text(a + 0.004, yi + 0.19, f"{100 * a:.1f}%", va="center", fontsize=8, color=INK)
        ax.text(b + 0.004, yi - 0.19, f"{100 * b:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, df.problem, fontsize=8)
    ax.set_xlabel("доля строк")
    ax.set_title(f"Шум кандидатов: oasst2 ru — все {n} сообщений; Den4ikAI — {dia['rows_scanned']} строк "
                 f"(релевантность, секреты и язык — выборка {dia['sample']})", fontsize=9.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, "chat_candidates.png", run)


def fig_ingest(ingest: str, research: str) -> str:
    m, rt = load(ingest), load(research)["roundtrip"]
    fmts = list(FORMAT_RU)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    metrics = [("text_exact", "текст"), ("role_acc", "автор"), ("ts_exact", "время"), ("noise_drop", "шум отброшен")]
    x = np.arange(len(fmts))
    for k, (key, lab) in enumerate(metrics):
        lo = [m["per_format"][f][key]["ci95"][0] for f in fmts]
        ax.errorbar(x + (k - 1.5) * 0.16, [m["per_format"][f][key]["rate"] for f in fmts],
                    yerr=[np.array([m["per_format"][f][key]["rate"] for f in fmts]) - lo, [0] * len(fmts)],
                    fmt="o", ms=7, mec="white", mew=1.5, color=[BLUE, ORANGE, AQUA, GRAY][k], label=lab, capsize=0, lw=1.5)  # fmt: skip
    real = [rt[f]["exact_threads"] / rt["threads"] for f in fmts]
    ax.plot(x + 0.45, real, "D", ms=6, color=INK, label=f"реальный текст ({rt['threads']} диалогов oasst2)")
    ax.set_xticks(x, [FORMAT_RU[f] for f in fmts], fontsize=8.5)
    ax.set_ylim(0.9935, 1.0008)
    n = m["per_format"][fmts[0]]["messages"]
    ax.set_ylabel("доля верных (линия вниз — 95% ДИ)")
    ax.set_title(f"WhatsApp против истины генератора: {n} сообщений на формат", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower center", ncol=5, columnspacing=1.0, handletextpad=0.3)
    nc = m["name_collisions"]
    vals = [0.0, nc["role_error_rate"]]
    ax2.bar([0, 1], vals, 0.5, color=[BLUE, ORANGE])
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.003, f"{100 * v:.1f}%", ha="center", fontsize=9, color=INK)
    ax2.set_xticks([0, 1], ["имена различимы\n(Telegram id / телефон)", "одинаковые имена\nв экспорте WhatsApp"], fontsize=8)
    ax2.set_ylabel("ошибка роли автора")
    ax2.set_title(f"Совпадающие имена: {nc['personas']} персон, {nc['messages']} сообщений", fontsize=10)
    ax2.grid(axis="x", visible=False)
    return save(fig, "chat_ingest.png", f"{ingest} + {research}")


def fig_lora(run: str) -> str:
    m = load(run)
    s, pr = m["summary"], m["paired"]
    arms = ["clean", "unfiltered", "rejected"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1]})
    panels = ((axes[0], "test", "Δ NLL на отложенных диалогах\n(левее нуля — ответы предсказываются лучше)"),
              (axes[1], "general", "Δ NLL на общих текстах ru + kk\n(правее нуля — забывание)"))  # fmt: skip
    for ax, key, title in panels:
        for i, a in enumerate(arms):
            mean, (lo, hi) = s[a][f"{key}_delta_mean"], s[a][f"{key}_delta_ci95"]
            ax.plot([lo, hi], [i, i], color=ARM_COLOR[a], lw=2, solid_capstyle="round")
            ax.plot(mean, i, "o", color=ARM_COLOR[a], ms=9, mec="white", mew=2)
            ax.text(mean, i - 0.22, f"{mean:+.3f}", fontsize=8, color=INK, ha="center")
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.set_ylim(-0.6, len(arms) - 0.4)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("нат / токен")
    axes[0].set_yticks(range(len(arms)), [ARM_RU[a] for a in arms])
    axes[1].set_yticks(range(len(arms)), [""] * len(arms))
    ax = axes[2]
    pairs = [("clean_minus_unfiltered", "чистые − без фильтра"), ("clean_minus_rejected", "чистые − отбракованные")]
    for i, (key, _) in enumerate(pairs):
        mean, (lo, hi) = pr[key]["mean"], pr[key]["ci95"]
        color = ORANGE if "unfiltered" in key else AQUA
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(mean, i, "o", color=color, ms=9, mec="white", mew=2)
        ax.text(mean, i - 0.22, f"{mean:+.4f} [{lo:+.4f}; {hi:+.4f}]", fontsize=8, color=INK, ha="center")
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(range(len(pairs)), [lab for _, lab in pairs])
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.invert_yaxis()
    ax.set_title("Парная разность на тех же примерах\n(правее нуля — чистые хуже)", fontsize=9.5)
    ax.set_xlabel("нат / токен")
    fig.suptitle(f"LoRA на Qwen3-0.6B: {m['n_train_per_arm']} примеров × {m['runs']['clean'][0]['steps']} шагов × "
                 f"{len(m['runs']['clean'])} сида в каждой ветке; тест {m['n_test']} примеров; точка — среднее, "
                 "линия — 95% бутстреп-ДИ", fontsize=10.5, y=1.05)  # fmt: skip
    fig.tight_layout()
    return save(fig, "chat_lora.png", run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True)
    ap.add_argument("--ingest", required=True)
    ap.add_argument("--lora", required=True)
    args = ap.parse_args()
    style()
    shas: dict[str, Any] = {
        "chat_funnel.png": fig_funnel(args.research), "chat_quality.png": fig_quality(args.research),
        "chat_lengths.png": fig_lengths(args.research), "chat_activity.png": fig_activity(args.research),
        "chat_candidates.png": fig_candidates(args.research), "chat_ingest.png": fig_ingest(args.ingest, args.research),
        "chat_lora.png": fig_lora(args.lora),
    }  # fmt: skip
    sources = {"research": args.research, "ingest": args.ingest, "lora": args.lora}
    md = "Chat figures in docs/img, drawn only from these runs:\n\n" + "\n".join(f"- {k}: `{v}`" for k, v in sources.items())
    print(write_run({"suite": "chat_figures", "sources": sources}, {"png_sha256": shas}, md))  # noqa: T201


if __name__ == "__main__":
    main()
