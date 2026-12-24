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
    assert p.system_prompt("ок", "Сәлем") == p.KK
    assert p.system_prompt("ок", "Привет") == p.system_prompt("ок") == p.RU
    assert p.system_prompt("2+2?", "Сәлем") == p.KK + "\nДәл есеп: 2 + 2 = 4."


def test_history_is_bounded_and_starts_with_the_user(bot):
    a = object.__new__(bot.Assistant)
    a.name = bot.BIG_NAME
    a.manners = {"p00": (Path("p00"), 1.0), "p03": (Path("p03"), 0.75)}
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
    assert scales == [[0.0, 0.0], [0.0, 0.75], [0.0, 0.0]]  # a manner speaks its own language only


def test_json_only_requests_are_held_to_json(bot):
    a = object.__new__(bot.Assistant)
    a.name, a.manners = bot.NAME, {"p00": (Path("p00"), 1.0)}
    body = a.body([{"role": "user", "content": 'Верни только JSON с ключом "a": столица Перу?'}], 5, "p00")
    assert body["response_format"] == {"type": "json_object"} and body["lora"] == [{"id": 0, "scale": 0.0}]
    for q in ("Что такое JSON?", "Верни только JSON-массив из трёх чисел"):
        assert "response_format" not in a.body([{"role": "user", "content": q}], 5)


@pytest.mark.parametrize(("question", "expected"), [
    ("Сколько будет 347 умножить на 286?", "347 × 286 = 99242"), ("1284-ті 37-ге көбейтсе неше болады?", "1284 × 37 = 47508"),
    ("70-тен 25-ті алса неше қалады?", "70 − 25 = 45"), ("4 қосу 6 неше?", "4 + 6 = 10"), ("12,5*8", "12,5 × 8 = 100"),
    ("Сколько будет 1000 разделить на 7?", "1000 ÷ 7 ≈ 142,8571"), ("1 разделить на 0", ""), ("2+2*2", ""), ("Что было в 1941-1945 годах?", ""),
    ("У Маши 10 конфет, она съела 4. Сколько осталось?", ""), ("Привет", ""),
])  # fmt: skip
def test_one_operation_is_calculated_by_the_program(question, expected):
    p = load("prompt")
    assert p.calculation(question) == expected
    assert p.system_prompt(question).count(expected or "\nТочный расчёт") == bool(expected)


def test_a_looping_answer_is_noticed(bot):
    assert bot.without_loop("Привет! " + "Честно говоря, " * 5) == "Привет! Честно говоря,"
    for text in ("Честно говоря, " * 3, "ха-ха-ха-ха-ха-ха", "10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160", "- " + "сүт, нан, май; " * 2):
        assert bot.without_loop(text) == text


def test_manner_files_carry_their_strength(bot, tmp_path):
    for name in ("p03@0.75.gguf", "p00@1.0.gguf", "notes.txt", "other.gguf"):
        (tmp_path / name).touch()
    assert {k: v[1] for k, v in bot.manners(tmp_path).items()} == {"p03": 0.75, "p00": 1.0}


def test_download_resumes_and_rejects_a_wrong_checksum(bot, tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"uki" * 1000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    assert bot.download(src.as_uri(), good, tmp_path / "a" / "m.bin").read_bytes() == src.read_bytes()
    with pytest.raises(SystemExit, match="с ошибкой"):
        bot.download(src.as_uri(), "0" * 64, tmp_path / "b.bin")
    assert not (tmp_path / "b.bin").exists()
    assert not (tmp_path / "b.bin.part").exists()
