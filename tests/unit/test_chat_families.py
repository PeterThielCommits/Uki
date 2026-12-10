"""Lab fine-tuning for every candidate family: the training format must equal the model's own chat template.

Expected strings were rendered from each model's official `chat_template` (pinned revisions in
uki.lab.candidates; jinja, enable_thinking=False) for the conversation below, minus the closing terminator
after the last turn (a newline, or Phi's eos). SmolLM3 and Ministral also prepend a dated default system block
that the lab omits.
"""

from __future__ import annotations

import pytest

from uki.dataset.types import Example, Msg
from uki.lab.candidates import CANDIDATES
from uki.lab.families import lora_targets, template_for
from uki.train.masking import IGNORE, ChatTemplate, encode_example

CONV = (Msg("user", "Сәлем", False), Msg("assistant", "Привет!", False), Msg("user", "Как дела?", False),
        Msg("assistant", "Жақсы.", True))  # fmt: skip

QWEN = ("<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\nПривет!<|im_end|>\n<|im_start|>user\nКак дела?"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nЖақсы.<|im_end|>")  # fmt: skip
OFFICIAL = {
    "qwen3": QWEN,
    "qwen3.5": QWEN,
    "smollm3": "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\nПривет!<|im_end|>\n"
    "<|im_start|>user\nКак дела?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\nЖақсы.<|im_end|>",
    "granite4": "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think></think>"
    "Привет!<|im_end|>\n<|im_start|>user\nКак дела?<|im_end|>\n<|im_start|>assistant\n<think></think>Жақсы.<|im_end|>",
    "gemma4": "<bos><|turn>user\nСәлем<turn|>\n<|turn>model\nПривет!<turn|>\n<|turn>user\nКак дела?<turn|>\n"
    "<|turn>model\nЖақсы.<turn|>",
    "phi4": "<|user|>Сәлем<|end|><|assistant|>Привет!<|end|><|user|>Как дела?<|end|><|assistant|>Жақсы.<|end|>",
    "ministral3": "<s>[INST]Сәлем[/INST]Привет!</s>[INST]Как дела?[/INST]Жақсы.</s>",
}
GEN = {
    "qwen3": "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "smollm3": "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
    "granite4": "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "gemma4": "<bos><|turn>user\nСәлем<turn|>\n<|turn>model\n",
    "phi4": "<|user|>Сәлем<|end|><|assistant|>",
    "ministral3": "<s>[INST]Сәлем[/INST]",
}


def _chars(s: str) -> list[int]:
    return [ord(c) for c in s]


def _text(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def _encode(tpl: ChatTemplate, msgs: tuple[Msg, ...] = CONV, max_len: int = 4096) -> tuple[list[int], list[int]]:
    r = encode_example(Example("style", "ru", msgs, ("t",)), _chars, tpl, max_len)
    assert r is not None
    return r


@pytest.mark.parametrize("family", sorted(OFFICIAL))
def test_training_text_equals_the_official_chat_template(family: str) -> None:
    ids, _ = _encode(template_for(family))
    assert _text(ids) == OFFICIAL[family]


@pytest.mark.parametrize("family", sorted(OFFICIAL))
def test_only_the_reply_and_its_end_of_turn_are_trained(family: str) -> None:
    tpl = template_for(family)
    ids, labels = _encode(tpl)
    assert _text([i for i, y in zip(ids, labels, strict=True) if y != IGNORE]) == "Жақсы." + tpl.end


@pytest.mark.parametrize("family", sorted(GEN))
def test_generation_prompt_equals_the_official_one(family: str) -> None:
    assert template_for(family).prompt("Сәлем") == GEN[family]


def test_every_candidate_family_has_a_template() -> None:
    for c in CANDIDATES:
        assert isinstance(template_for(c.family), ChatTemplate)


def test_unknown_family_fails_loudly() -> None:
    with pytest.raises(ValueError, match="no chat template"):
        template_for("llama-x")


def test_default_template_is_unchanged_chatml() -> None:
    ids, labels = _encode(ChatTemplate(), CONV[-2:])
    assert _text(ids) == "<|im_start|>user\nКак дела?<|im_end|>\n<|im_start|>assistant\nЖақсы.<|im_end|>"
    assert ChatTemplate().prompt("x") == "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"


def test_truncation_keeps_bos_and_preamble_at_the_start() -> None:
    long_ctx = (Msg("user", "к" * 300, False), Msg("assistant", "Жақсы.", True))
    for family in ("gemma4", "granite4"):
        tpl = template_for(family)
        ids, labels = _encode(tpl, long_ctx, max_len=120)
        head = tpl.bos + tpl.preamble
        assert len(ids) == 120 and _text(ids).startswith(head) and _text(ids).endswith("Жақсы." + tpl.end)
        assert all(y == IGNORE for y in labels[: len(head)])


def test_target_that_cannot_fit_with_the_scaffold_is_dropped() -> None:
    tpl = template_for("gemma4")
    reply = "ж" * 40
    fits = len(tpl.bos + tpl.header("assistant") + reply + tpl.end)
    msgs = (Msg("user", "?", False), Msg("assistant", reply, True))
    assert encode_example(Example("style", "kk", msgs, ("t",)), _chars, tpl, fits) is not None
    assert encode_example(Example("style", "kk", msgs, ("t",)), _chars, tpl, fits - 1) is None


# --- LoRA targets: every attention and MLP projection of the text decoder, nothing from vision/audio/MTP towers ---
def _layers(prefix: str, n: int, mods: tuple[str, ...]) -> list[str]:
    return [f"{prefix}.layers.{i}.{m}" for i in range(n) for m in mods]


ATTN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def test_qwen3_targets_are_the_classic_seven_projections() -> None:
    names = _layers("model", 2, ATTN + MLP) + ["lm_head"]
    t = lora_targets(names)
    assert t.modules == tuple(sorted(_layers("model", 2, ATTN + MLP)))
    assert t.groups == {"q_proj": 2, "k_proj": 2, "v_proj": 2, "o_proj": 2, "gate_proj": 2, "up_proj": 2, "down_proj": 2}


def test_phi4_fused_projections_are_targeted() -> None:
    t = lora_targets(_layers("model", 2, ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")))
    assert t.groups == {"qkv_proj": 2, "o_proj": 2, "gate_up_proj": 2, "down_proj": 2}


def test_gemma4_skips_vision_and_audio_towers_and_reports_extras() -> None:
    lm = _layers("model.language_model", 2, (*ATTN, *MLP, "per_layer_input_gate", "per_layer_projection"))
    towers = _layers("model.vision_tower.encoder", 2, ("self_attn.q_proj.linear", "mlp.up_proj.linear"))
    towers += _layers("model.audio_tower", 2, ("self_attn.q_proj.linear", "lconv1d.linear_start.linear"))
    t = lora_targets(lm + towers + ["model.language_model.per_layer_model_projection"])
    assert all(m.startswith("model.language_model.layers.") for m in t.modules) and len(t.modules) == 14
    assert t.untargeted == {"per_layer_input_gate": 2, "per_layer_projection": 2}


def test_qwen35_hybrid_layers_target_linear_attention_too() -> None:
    linear = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
              "linear_attn.out_proj")  # fmt: skip
    names = _layers("model.language_model", 3, linear + MLP)  # layers 0-2: gated delta net
    names += [f"model.language_model.layers.3.{m}" for m in ATTN + MLP]  # every 4th layer: full attention
    names += _layers("mtp", 1, ATTN + MLP) + ["model.visual.blocks.0.attn.qkv"]
    t = lora_targets(names)
    assert {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "down_proj"} <= set(t.groups)
    assert not any(m.startswith(("mtp.", "model.visual")) for m in t.modules)
    assert t.untargeted == {"in_proj_a": 3, "in_proj_b": 3}


def test_a_decoder_layer_without_attention_or_mlp_targets_fails_loudly() -> None:
    with pytest.raises(ValueError, match="layer 1"):
        lora_targets(_layers("model", 1, ATTN + MLP) + _layers("model", 2, ("mixer.in_proj",))[1:])
    with pytest.raises(ValueError, match="no decoder"):
        lora_targets(["vision.blocks.0.qkv", "lm_head"])


def test_ministral_system_turn_uses_its_own_markers() -> None:
    msgs = (Msg("system", "Ты Уки.", False), Msg("user", "Сәлем", False), Msg("assistant", "Привет!", True))
    ids, _ = _encode(template_for("ministral3"), msgs)
    assert _text(ids) == "<s>[SYSTEM_PROMPT]Ты Уки.[/SYSTEM_PROMPT][INST]Сәлем[/INST]Привет!</s>"


def test_peft_wrapped_names_are_recognised() -> None:
    t = lora_targets(["base_model.model." + n for n in _layers("model", 1, ATTN + MLP)])
    assert len(t.modules) == 7
