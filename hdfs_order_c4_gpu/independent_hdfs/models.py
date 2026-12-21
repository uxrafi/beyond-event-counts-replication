"""Encoder-only reference network from the documented paper configuration.

Unspecified implementation choices (activation, normalization order,
initialization) use explicit conventional PyTorch defaults. Do not assume
checkpoint compatibility with any prior implementation.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_len: int = 50
    embedding: int = 128
    heads: int = 4
    layers: int = 2
    width: int = 256
    dropout: float = .1
    use_positions: bool = False


class TraceTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.embedding, padding_idx=0)
        self.positions = nn.Embedding(config.max_len, config.embedding)
        self.input_dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerEncoderLayer(d_model=config.embedding, nhead=config.heads,
            dim_feedforward=config.width, dropout=config.dropout, activation="relu",
            batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(config.embedding, 1)
        if not config.use_positions:
            del self.positions  # preserve RNG initialization of all shared layers

    def forward(self, sequence):
        if sequence.ndim != 2 or sequence.shape[1] > self.config.max_len:
            raise ValueError("Expected [batch, length] input within configured capacity")
        padding = sequence.eq(0)
        if bool(padding.all(dim=1).any()):
            raise ValueError("Empty traces are not admissible")
        pos = torch.arange(sequence.shape[1], device=sequence.device)
        encoded = self.tokens(sequence) * math.sqrt(self.config.embedding)
        if self.config.use_positions:
            encoded = encoded + self.positions(pos)[None]
        encoded = self.encoder(self.input_dropout(encoded), src_key_padding_mask=padding)
        mask = (~padding).unsqueeze(-1)
        pooled = (encoded.masked_fill(~mask, 0.)).sum(dim=1) / mask.sum(dim=1)
        return self.classifier(pooled).squeeze(-1)
