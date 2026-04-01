from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .hybrid_llm_transformer import PositionalEncoding


@dataclass
class VanillaTransformerConfig:
    d_features: int
    window_size: int
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1


class VanillaTimeSeriesTransformer(nn.Module):
    """
    Baseline Transformer that only uses numerical features X_i.
    """

    def __init__(self, config: VanillaTransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(config.d_features, config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.positional_encoding = PositionalEncoding(config.d_model, dropout=config.dropout)
        self.output_head = nn.Linear(config.d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, seq_len, d_features]
        returns: y_hat: [batch, 1]
        """
        x_proj = self.input_proj(x)
        x_proj = self.positional_encoding(x_proj)
        enc = self.encoder(x_proj)
        last = enc[:, -1, :]
        y_hat = self.output_head(last)
        return y_hat


__all__ = ["VanillaTransformerConfig", "VanillaTimeSeriesTransformer"]

