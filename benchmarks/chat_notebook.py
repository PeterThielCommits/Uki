"""Build and execute docs/research/chat_datasets.ipynb: the chat-dataset research as a readable notebook.

The notebook reads ONLY committed runs (reports/<run_id>/metrics.json), so every table and chart in it can be traced
to a run_id, and re-executing it on another machine gives the same numbers. Libraries: pandas, numpy, scipy,
matplotlib, seaborn.
Usage: python benchmarks/chat_notebook.py --research <run_id> --ingest <run_id> --lora <run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "research" / "chat_datasets.ipynb"


def cells(research: str, ingest: str, lora: str) -> list[nbformat.NotebookNode]:
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    return [
        md(f"""# Исследование датасетов чатов: Telegram, WhatsApp и чистые данные для обучения

Ноутбук читает только закоммиченные прогоны, у каждого числа есть `run_id`:

| Прогон | Что в нём | `run_id` |
|---|---|---|
| исследование датасетов | аудит кандидатов, правила отбора oasst2, распределения, реальный текст через импорт | `{research}` |
| импорт мессенджеров | Telegram против WhatsApp (4 формата телефонов) на синтетических персонах | `{ingest}` |
| обучение LoRA | Qwen3-0.6B: чистые / без фильтра / отбракованные данные | `{lora}` |

Команды воспроизведения — в `docs/ml/REPORTS/M2-chats.md`. Библиотеки: pandas, numpy, scipy, matplotlib, seaborn."""),
        code(f"""import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path.cwd()
while not (ROOT / "reports").exists():
    ROOT = ROOT.parent
load = lambda run: json.loads((ROOT / "reports" / run / "metrics.json").read_text(encoding="utf-8"))
R, I, L = load("{research}"), load("{ingest}"), load("{lora}")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
sns.set_theme(style="whitegrid", rc={{"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110}})
pd.set_option("display.precision", 4)"""),
        md("## 1. Кандидаты\n\nРешение по каждому набору записано до обучения: лицензия, кто писал текст, согласие, метки качества."),
        code("""pd.DataFrame(R["candidates"]).set_index("id")"""),
        md("## 2. Языки oasst2\n\nРусский — третий язык набора; казахских сообщений нет совсем, поэтому обучение на реальном тексте проверено только на русском."),
        code("""langs = pd.Series(R["oasst2"]["by_lang_top"]).rename("сообщений").to_frame()
langs["доля"] = langs["сообщений"] / R["oasst2"]["messages"]
ax = sns.barplot(x=langs["сообщений"], y=langs.index, color=GRAY)
ax.patches[list(langs.index).index("ru")].set_color(BLUE)
ax.set(title=f"oasst2: {R['oasst2']['messages']} сообщений; kk: {R['oasst2']['kk_messages']}", xlabel="сообщений", ylabel="")
plt.show()
langs.head(5)"""),
        md("## 3. Правила отбора\n\nСообщение чистое, только если не сработало ни одно из 15 правил. `first` — первое сработавшее правило (сумма = числу отбракованных)."),
        code("""ru = R["oasst2"]["ru"]
funnel = pd.DataFrame({"any": ru["reasons_any"], "first": ru["reasons_first"]}).sort_values("any", ascending=False)
print(f"сообщений {ru['messages']}, чистых {ru['clean']} ({ru['clean_rate']:.3f}, 95% ДИ {ru['clean_ci95'][0]:.3f}–{ru['clean_ci95'][1]:.3f}), "
      f"в среднем правил на отбракованное {ru['reasons_per_rejected_mean']:.2f}; диалогов: чистых {ru['threads_clean']}, всех {ru['threads_all']}")
assert funnel["first"].sum() == ru["rejected"]
funnel"""),
        md("## 4. Чем чистые отличаются от отбракованных\n\nТест Манна–Уитни и δ Клиффа (доля пар, где чистое выше, минус доля, где ниже). «Качество» — одно из правил, поэтому его разница отчасти задана отбором; «полезность», «креативность» и «юмор» в правила не входят."),
        code("""d = ru["distributions"]
table = pd.DataFrame({k: {"медиана чистых": v["median_clean"], "медиана отбракованных": v["median_rejected"],
                          "δ Клиффа": v["cliffs_delta"], "p Манна–Уитни": v["mannwhitney_p"], "n чистых": v["n_clean"],
                          "n отбракованных": v["n_rejected"]} for k, v in d.items()}).T
fig, axes = plt.subplots(1, len(d), figsize=(15, 3), sharey=True)
mids = np.arange(0.025, 1.0, 0.05)
for ax, (k, v) in zip(axes, d.items()):
    for grp, color in (("clean", BLUE), ("rejected", ORANGE)):
        h = np.array(v[f"hist_{grp}"], float)
        ax.fill_between(mids, h / h.sum(), step="mid", alpha=0.35, color=color, label=grp)
    ax.set_title(f"{k}: δ={v['cliffs_delta']:+.2f}")
axes[0].legend()
plt.show()
table"""),
        md("## 5. Длины сообщений\n\nKS-тест сравнивает длины чистых и отбракованных ответов. Ответы oasst2 длиннее сообщений мессенджера — это ограничение корпуса (ADR-0027)."),
        code("""bins = np.array(ru["log10_len_bins"]); mids = (bins[:-1] + bins[1:]) / 2
lens = pd.DataFrame({k: np.array(v, float) / max(1, sum(v)) for k, v in ru["log10_len_hist"].items()}, index=np.round(10 ** mids))
lens["Den4ikAI answers"] = np.array(R["dialogues_ru_audit"]["answer_log10_len_hist"], float) / sum(R["dialogues_ru_audit"]["answer_log10_len_hist"])
ax = lens.plot(logx=True, figsize=(9, 3.5), drawstyle="steps-mid", color=[BLUE, ORANGE, AQUA, GRAY, "#191919"])
ax.set(xlabel="символов", ylabel="доля", title=f"KS p (ответы: чистые против отбракованных) = {ru['len_ks_clean_vs_rejected_assistant']:.1e}")
plt.show()
pd.Series(ru["len_median_chars"]).rename("медиана, символов").to_frame()"""),
        md("## 6. Когда пишут люди (UTC)"),
        code("""heat = pd.DataFrame(ru["created_weekday_hour_utc"], index=["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
plt.figure(figsize=(11, 3))
sns.heatmap(heat, cmap="Blues", linewidths=0.5)
plt.title("чистые русские сообщения oasst2, день недели × час UTC")
plt.show()
chi2, p, dof, _ = stats.chi2_contingency(heat.values + 1)
print(f"χ² независимости дня и часа = {chi2:.0f}, dof = {dof}, p = {p:.1e}")"""),
        md("## 7. Аудит Den4ikAI/russian_dialogues (не обучаем)\n\nИсточник и согласие авторов не описаны; кроме того, измерим шум. 95% ДИ — Уилсона."),
        code("""a = R["dialogues_ru_audit"]
pd.DataFrame([{"проблема": k, "доля": a[k]["rate"], "ДИ low": a[k].get("ci95", [None, None])[0], "ДИ high": a[k].get("ci95", [None, None])[1]}
              for k in ("irrelevant", "secret_detected", "answer_not_ru", "answer_empty", "url")]
             + [{"проблема": "duplicate pair", "доля": a["dup_pair_rate"]}, {"проблема": "duplicate answer", "доля": a["dup_answer_rate"]},
                {"проблема": "most frequent answer share", "доля": a["top_answer_share"]}]).set_index("проблема")"""),
        md("## 8. Импорт: Telegram против WhatsApp\n\nСинтетика (генератор знает правду) и реальный текст oasst2 (markdown, код, многострочные ответы) в четырёх форматах телефонов."),
        code("""pf = pd.DataFrame({f: {"сообщений": v["messages"], "текст": v["text_exact"]["rate"], "автор": v["role_acc"]["rate"],
                       "время": v["ts_exact"]["rate"], "шум отброшен": v["noise_drop"]["rate"],
                       "паритет с TG": f"{v['parity_tg']['ok']}/{v['parity_tg']['n']}", "сообщ./с": round(v["msgs_per_s_median"]),
                       "примеров стиля": v["style_examples"]} for f, v in I["per_format"].items()}).T
rt = R["roundtrip"]
pf["реальный текст: диалогов байт-в-байт"] = [f"{rt[f]['exact_threads']}/{rt['threads']}" for f in pf.index]
print(f"Telegram: {I['telegram']['messages']} сообщений, {I['telegram']['style_examples']} примеров стиля; "
      f"реальный текст через Telegram: {rt['telegram']['exact_threads']}/{rt['threads']} диалогов")
print("совпадающие имена:", I["name_collisions"])
pf"""),
        md("## 9. Профиль чатов: синтетика против реального текста\n\nТолько агрегаты (`uki.dataset.chat_stats`)."),
        code("""cols = ["messages", "owner_share", "chars_p50", "chars_p90", "owner_chars_p50", "multiline_share", "emoji_share", "url_share", "style_examples", "sessions"]
prof = pd.DataFrame({"синтетика (TG + WA)": I["profiles"]["all"], "oasst2 как Telegram": rt["profile_telegram"],
                     "oasst2 как WhatsApp": rt["profile_whatsapp"]}).T[cols]
prof"""),
        md("## 10. Обучение: чистые, без фильтра, отбракованные\n\nРавное число примеров, шагов и сидов. Δ NLL — разница с базовой моделью на токен ответа; ниже нуля — модель лучше предсказывает ответы людей. Гипотезы H1 (чистые < без фильтра) и H2 (чистые < отбракованные) решает парный 95% бутстреп-ДИ."),
        code("""s = L["summary"]
res = pd.DataFrame({a: {"Δ тест": v["test_delta_mean"], "ДИ low": v["test_delta_ci95"][0], "ДИ high": v["test_delta_ci95"][1],
                        "Δ общие": v["general_delta_mean"], "Δ общие ru": v["general_delta_by_lang"]["ru"],
                        "Δ общие kk": v["general_delta_by_lang"]["kk"], "общие, %": v["general_delta_rel_pct"]} for a, v in s.items()}).T
per = pd.DataFrame(L["per_example_test_delta"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.6))
sns.violinplot(data=per, ax=ax1, palette=[BLUE, ORANGE, AQUA], inner="quartile", cut=0)
ax1.axhline(0, color=GRAY, ls="--"); ax1.set(title="Δ NLL по тестовым примерам (среднее по сидам)", ylabel="нат / токен")
for a, color in zip(per.columns, (BLUE, ORANGE, AQUA)):
    for k, r in enumerate(L["runs"][a]):
        ax2.plot(r["losses"], color=color, alpha=1 if k == 0 else 0.45, label=a if k == 0 else None)
ax2.set(title="loss обучения", xlabel="шаг"); ax2.legend()
plt.show()
print(f"база: тест {L['base_test_nll']:.4f}, общие {L['base_general_nll']:.4f} нат/токен; примеров на ветку {L['n_train_per_arm']}, тест {L['n_test']}")
print("целевые тексты теста в обучении:", L["test_target_in_train"])
res"""),
        code("""verdict = []
for k, v in L["paired"].items():
    lo, hi = v["ci95"]
    word = "подтверждена" if hi < 0 else ("обратный эффект" if lo > 0 else "не подтверждена (ДИ пересекает 0)")
    verdict.append({"сравнение": k, "разность": v["mean"], "ДИ low": lo, "ДИ high": hi, "чистые лучше, примеров": f"{v['clean_better_examples']}/{v['n']}", "гипотеза": word})
w = stats.wilcoxon(per["clean"], per["unfiltered"])
print(f"Уилкоксон (чистые против без фильтра, по примерам): p = {w.pvalue:.2e}")
pd.DataFrame(verdict).set_index("сравнение")"""),
        md("""## Выводы

- Импорт WhatsApp и Telegram дают одинаковые данные для обучения на синтетике и на реальном тексте; единственное, что WhatsApp не умеет, — различить двух участников с одним именем и пометить пересланное.
- Из кандидатов только oasst2 одновременно открыт, написан людьми с согласием и размечен по качеству и PII; после 15 правил остаётся около 80 % русских сообщений.
- Итог опыта «чистые против грязных» — в таблице выше: решение принимается по парному ДИ, без подгонки. Подробности и ограничения — `docs/ml/REPORTS/M2-chats.md`."""),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True)
    ap.add_argument("--ingest", required=True)
    ap.add_argument("--lora", required=True)
    args = ap.parse_args()
    nb = nbformat.v4.new_notebook()
    nb["cells"] = cells(args.research, args.ingest, args.lora)
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    print(OUT)  # noqa: T201


if __name__ == "__main__":
    main()
