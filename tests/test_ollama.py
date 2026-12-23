import pytest
from wserf_ai.ollama import OllamaClient

def test_rejects_non_loopback_endpoint():
    with pytest.raises(ValueError):
        OllamaClient(base_url="https://example.com")

def test_accepts_loopback_endpoint():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="local-model")
    assert client.model == "local-model"
