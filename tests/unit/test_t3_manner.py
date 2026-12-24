import random

import pytest

from benchmarks import t3_manner_train as t
from benchmarks.c1_chat_base import CHECK, DEV, FINAL
from benchmarks.t3_questions import FRESH, TEST
from uki.synth.personas import make_personas

P = make_personas(24, 42)
KK, RU = ("Су неше градуста қайнайды?", "Су 100 градуста қайнайды."), ("Столица Франции?", "Столица Франции — Париж.")


@pytest.mark.parametrize("i", [0, 3, 6])
def test_manner_keeps_the_answer_and_does_not_mix_languages(i):
    p, foreign = P[i], KK if P[i].lang_profile != "kk" else RU
    own = RU if foreign is KK else KK
    outs = [t.manner(p, *own, random.Random(s)) for s in range(60)]
    core = own[1].rstrip(".").lower()
    assert all(core in o.lower() for o in outs)
    assert sum(t.marked(p, o) for o in outs) > 36
    assert not any(p.style.catchphrase in t.manner(p, *foreign, random.Random(s)).lower() for s in range(60))
    assert not t.marked(p, own[1])


def test_no_evaluation_question_is_trained_on():
    import json

    rows = [json.loads(x) for x in (t.ROOT / "docs/ml/REPORTS/T3/teacher.jsonl").read_text(encoding="utf-8").splitlines()]
    asked = {r["q"] for r in rows} | {q for q, _ in t.PLAIN}
    assert not asked & ({q for s in (DEV, FINAL, CHECK) for q, _ in s} | set(TEST) | set(FRESH))
    assert not set(FRESH) & ({q for s in (DEV, FINAL, CHECK) for q, _ in s} | set(TEST))
    fit, dev = t.split(rows)
    assert not {r["q"] for r in fit} & {r["q"] for r in dev}
    assert all(a == next(r["a"] for r in fit if r["q"] == q) for _, q, a in t.examples(None, rows, 42) if q in {r["q"] for r in fit})
