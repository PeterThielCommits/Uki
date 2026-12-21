"""Integration: LoRA training loop on a tiny random Qwen3 (no weights download, CPU, seconds)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from uki.dataset.types import Example, Msg  # noqa: E402
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, train_lora  # noqa: E402
from uki.train.masking import ChatTemplate  # noqa: E402

VOCAB = 997


def encode(s: str) -> list[int]:
    return [ord(c) % (VOCAB - 3) + 3 for c in s]


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)  # fmt: skip
    return Qwen3ForCausalLM(cfg)


def examples(n: int) -> list[Example]:
    return [
        Example(
            "style", "ru", (Msg("user", f"вопрос {i % 3}", False), Msg("assistant", "ну привет)) 🙂", True)), (f"r{i}",)
        )
        for i in range(n)
    ]


RECIPE = LoraRecipe(
    rank=8, alpha=16, lr=5e-3, epochs=6, micro_batch=2, grad_accum=2, max_len=64, seed=42, targets=("q_proj", "v_proj")
)


def test_training_reduces_holdout_nll() -> None:
    model = tiny_model()
    hold = examples(4)
    before = evaluate_nll(model, hold, encode, ChatTemplate(), max_len=64)
    res = train_lora(model, examples(16), encode, ChatTemplate(), RECIPE, pad_id=0)
    after = evaluate_nll(res.model, hold, encode, ChatTemplate(), max_len=64)
    assert after < before - 0.3
    assert res.steps > 0 and res.tokens_trained > 0


def test_training_is_deterministic_on_cpu() -> None:
    a = train_lora(tiny_model(), examples(16), encode, ChatTemplate(), RECIPE, pad_id=0)
    b = train_lora(tiny_model(), examples(16), encode, ChatTemplate(), RECIPE, pad_id=0)
    assert a.losses == pytest.approx(b.losses, abs=1e-6)


def test_base_weights_frozen_and_adapter_scale_controls_effect() -> None:
    from uki.lab.lora_lab import set_adapter_scale

    model = tiny_model()
    base_before = {k: v.clone() for k, v in model.state_dict().items()}
    res = train_lora(model, examples(16), encode, ChatTemplate(), RECIPE, pad_id=0)
    hold = examples(4)
    full = evaluate_nll(res.model, hold, encode, ChatTemplate(), 64)
    set_adapter_scale(res.model, 0.0)
    zero = evaluate_nll(res.model, hold, encode, ChatTemplate(), 64)
    base_nll = evaluate_nll(tiny_model(), hold, encode, ChatTemplate(), 64)
    assert zero == pytest.approx(base_nll, abs=1e-4)  # scale 0 == base model
    assert full < zero
    set_adapter_scale(res.model, 1.0)
    assert evaluate_nll(res.model, hold, encode, ChatTemplate(), 64) == pytest.approx(full, abs=1e-5)
    merged = {k: v for k, v in res.model.state_dict().items() if "lora_" not in k and "base_layer" not in k}
    assert merged  # base tensors untouched
    for k, v in base_before.items():
        pk = k.replace(".weight", ".base_layer.weight") if any(t in k for t in ("q_proj", "v_proj")) else k
        key = pk if pk in res.model.state_dict() else "base_model.model." + pk
        cand = res.model.state_dict().get(key)
        if cand is not None:
            assert torch.equal(cand, v)


def test_save_adapter_writes_header(tmp_path) -> None:
    from uki.lab.lora_lab import save_adapter

    res = train_lora(tiny_model(), examples(8), encode, ChatTemplate(), RECIPE, pad_id=0)
    path = save_adapter(res.model, tmp_path / "adapter.safetensors", {"base_model_id": "tiny", "rank": "8"})
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        meta = f.metadata()
        assert meta["base_model_id"] == "tiny" and meta["format_version"] == "1"
        assert any("lora_A" in k for k in f.keys())  # noqa: SIM118


def test_train_refuses_empty_dataset() -> None:
    with pytest.raises(ValueError, match="no trainable examples"):
        train_lora(tiny_model(), [], encode, ChatTemplate(), RECIPE, pad_id=0)


def test_partial_last_batch_is_trained_not_dropped() -> None:
    """Review H3: 15 rows with 8 per step must give 2 steps and see every row."""
    recipe = LoraRecipe(rank=8, alpha=16, lr=1e-3, epochs=1, micro_batch=1, grad_accum=8, max_len=64, seed=1,
                        targets=("q_proj", "v_proj"))  # fmt: skip
    res = train_lora(tiny_model(), examples(15), encode, ChatTemplate(), recipe, pad_id=0)
    assert res.steps == 2
    per_example = len(encode("ну привет)) 🙂")) + len("<|im_end|>")
    assert res.tokens_trained >= 15 * (per_example - 1)


def test_evaluate_nll_on_nothing_is_an_error_not_a_perfect_score() -> None:
    with pytest.raises(ValueError, match="no scorable"):
        evaluate_nll(tiny_model(), [], encode, ChatTemplate(), max_len=64)


@pytest.mark.parametrize(
    "kw", [{"micro_batch": 0}, {"grad_accum": 0}, {"epochs": 0}, {"max_steps": 0}, {"warmup_frac": 1.0}, {"rank": 0}]
)
def test_lora_recipe_validates_its_fields(kw) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        LoraRecipe(**kw)


def test_train_result_is_immutable() -> None:
    res = train_lora(tiny_model(), examples(8), encode, ChatTemplate(), RECIPE, pad_id=0)
    assert isinstance(res.losses, tuple)
    with pytest.raises(AttributeError):
        res.steps = 0  # type: ignore[misc]


def test_exposure_detects_a_memorised_canary_and_not_an_unseen_one() -> None:
    from uki.lab.canary import canary_exposure

    secret, unseen = "X7Q2M9", "K4B8Z1"
    seen_ex = [
        Example("style", "ru", (Msg("user", "скинь", False), Msg("assistant", f"код {secret}", True)), (f"s{i}",))
        for i in range(16)
    ]
    ctx = f"{ChatTemplate().header('user')}скинь{ChatTemplate().end}\n{ChatTemplate().header('assistant')}код "
    model = tiny_model()
    items = [(ctx, secret), (ctx, unseen)]
    base = canary_exposure(model, encode, items, n_decoys=40)
    res = train_lora(model, seen_ex, encode, ChatTemplate(), RECIPE, pad_id=0)
    tuned = canary_exposure(res.model, encode, items, n_decoys=40)
    assert tuned[0].rank == 1 and tuned[0].exposure_bits > base[0].exposure_bits + 2
    assert tuned[1].rank > 1  # a secret the model never saw is not singled out


# --- families: automatic LoRA targets and the model's own chat format (uki.lab.families) -------------------------------
def test_auto_targets_on_qwen3_are_the_seven_projections_of_every_layer() -> None:
    res = train_lora(tiny_model(), examples(8), encode, ChatTemplate(), LoraRecipe(max_len=64, max_steps=1), pad_id=0)
    assert res.targets is not None and len(res.targets.modules) == 2 * 7
    assert set(res.targets.groups) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    lora = {n.split(".lora_A")[0].removeprefix("base_model.model.") for n, _ in res.model.named_parameters() if ".lora_A" in n}
    assert lora == set(res.targets.modules)


def test_auto_targets_cover_phi3_fused_projections_and_training_learns() -> None:
    from transformers import Phi3Config, Phi3ForCausalLM

    from uki.lab.families import template_for

    torch.manual_seed(0)
    cfg = Phi3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2)  # fmt: skip
    tpl = template_for("phi4")
    hold = examples(4)
    model = Phi3ForCausalLM(cfg)
    before = evaluate_nll(model, hold, encode, tpl, max_len=64)
    res = train_lora(model, examples(16), encode, tpl, RECIPE.__class__(**{**RECIPE.__dict__, "targets": ()}), pad_id=0)
    assert res.targets is not None and set(res.targets.groups) == {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
    assert evaluate_nll(res.model, hold, encode, tpl, max_len=64) < before


def test_on_step_sees_every_optimizer_step():
    seen: list[int] = []
    recipe = LoraRecipe(rank=4, alpha=8, micro_batch=1, grad_accum=2, max_steps=3, epochs=2, max_len=64)
    res = train_lora(tiny_model(), examples(12), encode, ChatTemplate(), recipe, 0, on_step=lambda s, _m: seen.append(s))
    assert seen == [1, 2, 3] == list(range(1, res.steps + 1))


def test_k1_defaults_and_legacy_recipe() -> None:
    """ADR-0038: the default is the K1b-GPU winner (all projections, r16, alpha 2r, lr 3e-4); legacy() is the pre-K1 lr 1e-4."""
    k1, old = LoraRecipe(), LoraRecipe.legacy()
    assert (k1.rank, k1.alpha, k1.lr) == (16, 32, 3e-4)
    assert (old.rank, old.alpha, old.lr) == (16, 32, 1e-4)
    assert LoraRecipe.legacy(lr=5e-5, seed=3).lr == 5e-5  # explicit fields win over the legacy defaults
    assert old.max_len == k1.max_len and old.targets == k1.targets == ()  # only the learning rate differs


def test_bad_export_preserves_previous_adapter(tmp_path, monkeypatch) -> None:
    from uki.lab import lora_lab

    path = tmp_path / "nested" / "adapter.safetensors"
    model = torch.nn.Module()
    with pytest.raises(ValueError, match="missing"):
        lora_lab.save_adapter(model, path, {})
    model.register_buffer("lora_A", torch.ones(2))
    lora_lab.save_adapter(model, path, {})
    previous = path.read_bytes()
    model.lora_A[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        lora_lab.save_adapter(model, path, {})
    model.lora_A[0] = 2
    monkeypatch.setattr(lora_lab, "save_file", lambda state, file, metadata: type(path)(file).write_bytes(previous))
    with pytest.raises(ValueError, match="tensor changed"):
        lora_lab.save_adapter(model, path, {})
    assert path.read_bytes() == previous
