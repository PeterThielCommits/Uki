"""Review 5: MC scoring takes any number of options and matches a full forward through the KV cache."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from uki.lab.mc_eval import McItem, score_items  # noqa: E402

VOCAB = 997


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)  # fmt: skip
    return Qwen3ForCausalLM(cfg).eval()


class _Tok:
    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(c) % (VOCAB - 3) + 3 for c in text]])}


@pytest.mark.parametrize("k", [2, 3, 5])
def test_mc_scoring_takes_any_number_of_options(k: int) -> None:
    items = [McItem("Passage: x\nQuestion: y\nAnswer:", tuple(f"вариант {i}" for i in range(k)), k - 1)]
    res = score_items(tiny_model(), _Tok(), items)
    assert res["n"] == 1 and len(res["per_item"]) == 1


def test_mc_scoring_of_no_items_is_refused() -> None:
    with pytest.raises(ValueError):
        score_items(tiny_model(), _Tok(), [])


@pytest.mark.filterwarnings("error::FutureWarning")  # no deprecated KV-cache argument (removed in transformers 5.40)
@pytest.mark.parametrize("peft_wrapped", [False, True])
def test_option_logprobs_through_the_cache_equal_a_full_forward(peft_wrapped: bool) -> None:
    from peft import LoraConfig, get_peft_model

    from uki.lab.mc_eval import option_logprobs

    model = tiny_model()
    if peft_wrapped:
        model = get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj"], task_type="CAUSAL_LM")).eval()
    tok, item = _Tok(), McItem("Passage: abc\nQuestion: d?\nAnswer:", ("да", "нет", "может быть"), 0)
    got = option_logprobs(model, tok, item)
    prefix = tok(item.prefix)["input_ids"]
    for opt, lp in zip(item.options, got, strict=True):
        cont = tok(" " + opt)["input_ids"]
        with torch.no_grad():
            logits = model(input_ids=torch.cat([prefix, cont], 1)).logits[0].float()
        logp = torch.log_softmax(logits[prefix.size(1) - 1 : -1], -1).gather(1, cont[0][:, None]).sum()
        assert lp == pytest.approx(float(logp), abs=1e-4)
