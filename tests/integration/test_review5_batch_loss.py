"""Review 5: the target-only LM-head loss equals the full-logits loss, gradients included."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from uki.lab.lora_lab import batch_loss  # noqa: E402
from uki.train.masking import IGNORE, batch_pad  # noqa: E402

VOCAB = 997


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)  # fmt: skip
    return Qwen3ForCausalLM(cfg).eval()


def _full_loss(model, rows, pad_id):
    ids, labels, mask = (torch.tensor(x) for x in batch_pad(rows, pad_id))
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    t = labels[:, 1:]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, VOCAB), t.reshape(-1), ignore_index=IGNORE,
                                             reduction="sum")  # fmt: skip
    return loss, int((t != IGNORE).sum())


def _rows():
    g = torch.Generator().manual_seed(1)
    out = []
    for length, reply in ((40, 10), (25, 25), (33, 0), (18, 5)):  # one row with no target at all
        ids = torch.randint(3, VOCAB, (length,), generator=g).tolist()
        out.append((ids, [IGNORE] * (length - reply) + ids[length - reply :]))
    return out


def test_batch_loss_equals_the_full_logits_loss_and_its_gradient() -> None:
    model = tiny_model()
    rows = _rows()
    a, n_a = batch_loss(model, rows, 0)
    (a / n_a).backward()
    grads_a = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad()
    b, n_b = _full_loss(model, rows, 0)
    (b / n_b).backward()
    grads_b = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    assert n_a == n_b and torch.allclose(a, b, rtol=1e-5)
    assert all(torch.allclose(x, y, atol=1e-6, rtol=1e-4) for x, y in zip(grads_a, grads_b, strict=True))


def test_batch_loss_of_rows_without_targets_is_zero() -> None:
    loss, n = batch_loss(tiny_model(), [([5, 6, 7], [IGNORE] * 3)], 0)
    assert n == 0 and float(loss.detach()) == 0.0
