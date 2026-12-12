"""Lab device selection: CPU by default, explicit and fail-closed for CUDA; batches follow the model's device."""

import pytest

torch = pytest.importorskip("torch")

from uki.lab.device import lab_device, model_device, to_model  # noqa: E402


def test_default_is_cpu(monkeypatch):
    monkeypatch.delenv("UKI_DEVICE", raising=False)
    assert lab_device() == torch.device("cpu")


def test_blank_env_is_cpu(monkeypatch):
    monkeypatch.setenv("UKI_DEVICE", "  ")
    assert lab_device().type == "cpu"


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_cuda_requested_without_cuda_fails_closed(monkeypatch):
    monkeypatch.setenv("UKI_DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        lab_device()


def test_tensors_follow_the_model():
    model = torch.nn.Linear(2, 2)
    assert model_device(model).type == "cpu"
    (t,) = to_model(model, torch.zeros(1))
    assert t.device == model_device(model)
