"""tools/chat/chat.py is self-contained (it ships without the uki package): its copies of the rules must match ours."""

import importlib.util
from pathlib import Path

import pytest

from uki.lab.families import template_for
from uki.runtime import decoding

pytest.importorskip("peft")


@pytest.fixture(scope="module")
def chat():
    path = Path(__file__).parents[2] / "tools/chat/chat.py"
    spec = importlib.util.spec_from_file_location("local_chat", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prompt_is_the_training_format(chat):
    assert chat.prompt([{"role": "user", "content": "Привет"}]) == template_for("qwen3").prompt("Привет")


def test_loop_stop_follows_adr_0041(chat):
    assert chat.looped([1, 2, 3, 4, 5, 6, 7, 8] * 4)
    assert chat.looped([9] * decoding.DEFAULT_LOOP_MIN_SPAN)
    assert not chat.looped([9] * (decoding.DEFAULT_LOOP_MIN_SPAN - 1))
    assert not chat.looped([1, 2, 3, 4, 5, 6, 7, 8] * 3)
    assert not chat.looped(list(range(200)))
    assert (chat.PENALTY, chat.MAX_NEW) == (decoding.DEFAULT_REPETITION_PENALTY, decoding.DEFAULT_MAX_NEW_TOKENS)
