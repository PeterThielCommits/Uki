import pytest

from uki.lab.reread import compare_reread


def test_same_prompt_and_adapter_with_context_budget() -> None:
    calls = []

    def answer(prompt: str) -> str:
        calls.append(prompt)
        return "сәлем" if "\n" in prompt else "привет"

    result = compare_reread(["а", "длинный", " "], ["сәлем"], answer, lambda s: len(s) + 2, budget=6, seed=42)
    assert calls == ["а", "а\n\nа"]
    assert result["skipped_budget"] == result["skipped_blank"] == 1
    assert result["single_tokens"] == 3
    assert result["double_tokens"] == 6
    assert result["summary"]["tuned_closer"] == 1


def test_no_eligible_prompts() -> None:
    result = compare_reread(["abc"], ["ok"], str, len, budget=7, seed=1)
    assert result["summary"]["mean_delta"] is None
    with pytest.raises(ValueError):
        compare_reread([], ["ok"], str, len, budget=0, seed=1)


def test_secret_in_second_answer_drops_whole_pair() -> None:
    def answer(prompt: str) -> str:
        return "пароль: qwerty12345" if "\n" in prompt else "ок"

    result = compare_reread(["вопрос"], ["ок"], answer, len, budget=100, seed=42)
    assert result["summary"]["cards"] == 0
    assert result["summary"]["dropped_pii"] == 1
    assert "qwerty" not in str(result)
