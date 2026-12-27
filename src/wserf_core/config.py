"""Validated configuration for the first Wserf Core decoder-only Transformer."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 259
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be at least 4")
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_head < 1 or self.n_embd < 1:
            raise ValueError("n_head and n_embd must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, int | float]) -> "ModelConfig":
        return cls(**data)
