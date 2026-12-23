import pytest
from wserf_ai.ollama import OllamaClient

def test_rejects_non_loopback_endpoint():
    with pytest.raises(ValueError):
        OllamaClient(base_url="https://example.com")

def test_accepts_loopback_endpoint():
    client = OllamaClient(base_url="http://127.0.0.1:11434", model="local-model")
    assert client.model == "local-model"

def test_rejects_hostname_prefix_spoof():
    with pytest.raises(ValueError):
        OllamaClient(base_url="http://127.0.0.1.attacker.invalid:11434")

def test_rejects_remote_https_endpoint():
    with pytest.raises(ValueError):
        OllamaClient(base_url="https://localhost:11434")
