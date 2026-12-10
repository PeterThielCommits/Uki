"""Per-family fine-tuning settings: the model's own chat format and its LoRA target modules (lab-only, no torch).

Templates follow each candidate's official `chat_template` at the pinned revision (uki.lab.candidates), rendered in
non-thinking mode; tests/unit/test_chat_families.py holds the rendered strings. Training in any other format teaches
the adapter a prompt layout the model never sees at inference.

LoRA targets are every attention / token-mixer and MLP projection of the *text decoder* layers, found by module name
(the caller passes the names of nn.Linear modules). Vision and audio towers, multi-token-prediction heads, embeddings
and lm_head are never targeted. A suffix list such as ("q_proj", ..., "down_proj") silently missed Phi's fused
`qkv_proj`/`gate_up_proj` and Qwen3.5's linear-attention projections, and matched Gemma's vision/audio towers.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from uki.train.masking import ChatTemplate

_TEMPLATES: dict[str, ChatTemplate] = {
    "qwen3": ChatTemplate(think="<think>\n\n</think>\n\n", think_scope="last"),
    "qwen3.5": ChatTemplate(think="<think>\n\n</think>\n\n", think_scope="last"),
    "smollm3": ChatTemplate(think="<think>\n\n</think>\n", think_scope="all"),  # its dated system block is omitted
    "granite4": ChatTemplate(preamble="<|im_start|>system\n<|im_end|>\n", think="<think></think>", think_scope="all"),
    "gemma4": ChatTemplate(start="<|turn>", end="<turn|>", assistant_role="model", bos="<bos>"),
    "phi4": ChatTemplate(start="<|", end="<|end|>", header_suffix="|>", turn_sep=""),
    "ministral3": ChatTemplate(  # its default dated system prompt is omitted, as for SmolLM3
        end="</s>", turn_sep="", bos="<s>",
        opens=(("system", "[SYSTEM_PROMPT]"), ("user", "[INST]"), ("assistant", "")),
        closes=(("system", "[/SYSTEM_PROMPT]"), ("user", "[/INST]")),
    ),
}

_DECODER = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(?:.+\.)?([A-Za-z0-9_]+)$"
)  # optional peft wrapper, then text-decoder layers; towers (vision_tower., audio_tower., visual., mtp.) never match
MIXER = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "in_proj_qkv", "in_proj_z", "out_proj"})
MLP = frozenset({"gate_proj", "up_proj", "down_proj", "gate_up_proj"})


def template_for(family: str) -> ChatTemplate:
    if family not in _TEMPLATES:
        raise ValueError(f"no chat template for model family {family!r}; known: {sorted(_TEMPLATES)}")
    return _TEMPLATES[family]


@dataclass(frozen=True)
class LoraTargets:
    modules: tuple[str, ...]  # full module names, sorted
    groups: dict[str, int]  # projection name -> number of targeted modules with that name
    untargeted: dict[str, int]  # other Linear modules inside decoder layers (reported, not trained)


def lora_targets(linear_names: Iterable[str]) -> LoraTargets:
    """Decoder-layer attention/mixer and MLP projections; each decoder layer must have both kinds."""
    per_layer: dict[int, set[str]] = {}
    chosen: list[str] = []
    other: Counter[str] = Counter()
    for name in linear_names:
        m = _DECODER.match(name)
        if not m:
            continue
        layer, leaf = int(m.group(1)), m.group(2)
        kinds = per_layer.setdefault(layer, set())
        if leaf in MIXER or leaf in MLP:
            chosen.append(name)
            kinds.add("mixer" if leaf in MIXER else "mlp")
        else:
            other[leaf] += 1
    if not per_layer:
        raise ValueError("no decoder layers found among the Linear modules")
    for layer, kinds in sorted(per_layer.items()):
        if kinds != {"mixer", "mlp"}:
            raise ValueError(f"decoder layer {layer} has no {'/'.join(sorted({'mixer', 'mlp'} - kinds))} projection")
    groups = Counter(n.rsplit(".", 1)[1] for n in chosen)
    return LoraTargets(tuple(sorted(chosen)), dict(groups), dict(other))
