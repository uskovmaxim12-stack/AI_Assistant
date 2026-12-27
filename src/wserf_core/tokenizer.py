"""Deterministic UTF-8 byte tokenizer.

Version 1 intentionally uses bytes rather than a learned BPE vocabulary. It can
represent every Unicode string, including Russian and English, without unknown
tokens. The trade-off is longer token sequences; BPE can be added as a new,
explicitly versioned tokenizer later.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

TOKENIZER_VERSION = "wserf-byte-v1"
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = BYTE_OFFSET + 256


class ByteTokenizer:
    version = TOKENIZER_VERSION
    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        ids = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            token = int(token_id)
            if token < 0 or token >= VOCAB_SIZE:
                raise ValueError(f"Token id {token} is outside vocabulary")
            if token < BYTE_OFFSET:
                if skip_special:
                    continue
                raise ValueError(f"Cannot decode special token id {token}")
            raw.append(token - BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "type": "utf8-byte",
            "vocab_size": self.vocab_size,
            "special_tokens": {
                "pad": self.pad_id,
                "bos": self.bos_id,
                "eos": self.eos_id,
            },
            "byte_offset": BYTE_OFFSET,
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version: {payload.get('version')!r}"
            )
        if payload.get("vocab_size") != VOCAB_SIZE:
            raise ValueError("Tokenizer vocabulary size does not match this implementation")
        return cls()
