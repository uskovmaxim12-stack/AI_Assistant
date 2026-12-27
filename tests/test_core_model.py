import pytest


def _torch_components():
    torch = pytest.importorskip("torch")
    from wserf_core.config import ModelConfig
    from wserf_core.model import WserfTransformer, count_parameters

    return torch, ModelConfig, WserfTransformer, count_parameters


def test_model_forward_and_loss_have_expected_shapes():
    torch, ModelConfig, WserfTransformer, count_parameters = _torch_components()
    config = ModelConfig(vocab_size=259, block_size=16, n_layer=2, n_head=2, n_embd=32)
    model = WserfTransformer(config)
    inputs = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert count_parameters(model) > 0


def test_model_rejects_context_longer_than_block_size():
    torch, ModelConfig, WserfTransformer, _ = _torch_components()
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = WserfTransformer(config)
    inputs = torch.randint(0, config.vocab_size, (1, 9))
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(inputs)


def test_model_generation_extends_sequence():
    torch, ModelConfig, WserfTransformer, _ = _torch_components()
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = WserfTransformer(config)
    prompt = torch.tensor([[1, 10, 11]])
    generated = model.generate(prompt, max_new_tokens=3)
    assert generated.shape == (1, 6)


def test_attention_is_causal():
    torch, ModelConfig, WserfTransformer, _ = _torch_components()
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = WserfTransformer(config).eval()
    original = torch.tensor([[1, 12, 13, 14]])
    changed_future = torch.tensor([[1, 12, 13, 99]])
    first_logits, _ = model(original)
    second_logits, _ = model(changed_future)
    assert torch.allclose(first_logits[:, :3], second_logits[:, :3], atol=1e-6)
