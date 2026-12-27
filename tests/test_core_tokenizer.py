import pytest

from wserf_core.tokenizer import BOS_ID, EOS_ID, VOCAB_SIZE, ByteTokenizer


def test_byte_tokenizer_round_trip_for_russian_and_english(tmp_path):
    tokenizer = ByteTokenizer()
    text = "Привет, Wserf Core! 你好"
    encoded = tokenizer.encode(text)
    assert encoded[0] == BOS_ID
    assert encoded[-1] == EOS_ID
    assert tokenizer.decode(encoded) == text
    assert VOCAB_SIZE == 259

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteTokenizer.load(path)
    assert restored.decode(restored.encode(text)) == text


def test_tokenizer_rejects_out_of_range_ids():
    with pytest.raises(ValueError):
        ByteTokenizer().decode([999])


def test_tokenizer_can_omit_special_tokens():
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode("text", add_bos=False, add_eos=False)
    assert tokenizer.decode(ids) == "text"


def test_tokenizer_rejects_negative_ids():
    with pytest.raises(ValueError):
        ByteTokenizer().decode([-1])
