"""tools/assistant ships without the uki package; these are the parts that work without the model."""

import datetime as dt
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2] / "tools/assistant"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bot():
    sys.path.insert(0, str(ROOT))
    try:
        yield load("assistant")
    finally:
        sys.path.remove(str(ROOT))
        sys.modules.pop("prompt", None)


@pytest.mark.parametrize("text", ["Сен кімсің?", "сен кимсин", "Салем, калайсын?", "Қазақша айтшы", "Гравитация деген не?", "Абай туралы айт", "Шаршадым.", "Бал арасы не жасайды?", "комектесши", "Тек JSON қайтар, кілті \"city\""])
def test_kazakh_is_recognised_with_and_without_its_own_letters(text):
    assert load("prompt").is_kk(text)


@pytest.mark.parametrize("text", ["Ты кто?", "Привет! Как дела?", "Сколько стоит бар?", "Мама мыла раму", "hello", "", "Не бери в голову", "Кто такой Ким?", "Расскажи про Атланту", "Как переводится «үй»?", "погода"])
def test_other_languages_are_not_kazakh(text):
    assert not load("prompt").is_kk(text)


def test_prompt_language_date_and_wordless_questions():
    p, day = load("prompt"), dt.date(2026, 12, 24)
    assert "Бүгін: 24.12.2026, бейсенбі." in p.system_prompt("Бүгін қай күн?", today=day)
    assert "Сегодня: 24.12.2026, четверг." in p.system_prompt("Какой сегодня день?", today=day)
    assert p.system_prompt("2+2?", "Сәлем") == p.system_prompt("ок", "Сәлем") == p.KK
    assert p.system_prompt("2+2?", "Привет") == p.system_prompt("2+2?") == p.RU


def test_history_is_bounded_and_starts_with_the_user(bot):
    a = object.__new__(bot.Assistant)
    a.name = bot.BIG_NAME
    a.manners = {"fix": (Path("fix"), 1.0), "p03": (Path("p03"), 0.75)}
    talk = [{"role": r, "content": f"{i} " + "я" * 900} for i in range(20) for r in ("user", "assistant")]
    msgs = a.body([*talk, {"role": "user", "content": "Сен кімсің?"}], 5)["messages"]
    assert [m["role"] for m in msgs[:2]] == ["system", "user"]
    assert msgs[-1]["content"] == "Сен кімсің?"
    assert "Тек қазақ" in msgs[0]["content"]
    assert sum(len(m["content"]) for m in msgs[1:]) <= bot.HISTORY_CHARS
    assert len(a.body([{"role": "user", "content": "я" * 9000}], 5)["messages"]) == 2
    system = a.body([{"role": "user", "content": "кто ты"}], 5)["messages"][0]["content"]
    assert bot.BIG_NAME in system and bot.NAME not in system
    asked = (("", "Сәлем"), ("p03", "Сәлем"), ("p03", "Привет"))
    scales = [[x["scale"] for x in a.body([{"role": "user", "content": q}], 5, m)["lora"]] for m, q in asked]
    assert scales == [[1.0, 0.0], [0.0, 0.75], [1.0, 0.0]]  # a manner speaks its own language only


def test_a_looping_answer_is_noticed(bot):
    assert bot.looping("Честно говоря, " * 5)
    for text in ("Честно говоря, " * 3, "ха-ха-ха-ха-ха-ха", "10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160", "- " + "сүт, нан, май; " * 2):
        assert not bot.looping(text)


def test_manner_files_carry_their_strength(bot, tmp_path):
    for name in ("p03@0.75.gguf", "fix@1.0.gguf", "notes.txt", "other.gguf"):
        (tmp_path / name).touch()
    assert {k: v[1] for k, v in bot.manners(tmp_path).items()} == {"p03": 0.75, "fix": 1.0}


def test_download_resumes_and_rejects_a_wrong_checksum(bot, tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"uki" * 1000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    assert bot.download(src.as_uri(), good, tmp_path / "a" / "m.bin").read_bytes() == src.read_bytes()
    with pytest.raises(SystemExit, match="с ошибкой"):
        bot.download(src.as_uri(), "0" * 64, tmp_path / "b.bin")
    assert not (tmp_path / "b.bin").exists()
    assert not (tmp_path / "b.bin.part").exists()
