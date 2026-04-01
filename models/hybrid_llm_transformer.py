from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
from torch import nn

from .llm_signal_generator import LLMSignalGenerator


@dataclass
class HybridTransformerConfig:
    d_features: int
    window_size: int
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    use_scalar_gate: bool = True


class DynamicGatingFusion(nn.Module):
    """
    Implements the dynamic gating mechanism described in Eq. (7)–(10), (9).

        Z_i = Concat(X_i, s_i, c_i)
        g_i = σ(W_g [X_i; s_i; c_i] + b_g)
        X̃_i = g_i ⊙ [s_i, c_i] + (1 − g_i) ⊙ X_i

    For simplicity, we implement a scalar gate per time step and project both
    X_i and [s_i, c_i] to a common dimension d_features first.
    """

    def __init__(self, d_features: int, use_scalar_gate: bool = True) -> None:
        super().__init__()
        self.d_features = d_features
        self.use_scalar_gate = use_scalar_gate

        # Project sentiment [s_i (3), c_i (1)] to feature dimension
        self.sentiment_proj = nn.Linear(4, d_features)

        # Gate network takes concatenated [X_i; s_i; c_i] as input
        gate_input_dim = d_features + 4
        if use_scalar_gate:
            self.gate_layer = nn.Linear(gate_input_dim, 1)
        else:
            self.gate_layer = nn.Linear(gate_input_dim, d_features)

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,  # [batch, seq, d_features]
        s: torch.Tensor,  # [batch, seq, 3]
        c: torch.Tensor,  # [batch, seq, 1]
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        sc = torch.cat([s, c], dim=-1)  # [batch, seq, 4]
        sc_proj = self.sentiment_proj(sc)  # [batch, seq, d_features]

        gate_input = torch.cat([x, sc], dim=-1)  # [batch, seq, d_features+4]
        g_raw = self.gate_layer(gate_input)  # [batch, seq, 1 or d_features]
        g = self.sigmoid(g_raw)

        if g.shape[-1] == 1:
            g = g.expand(-1, -1, self.d_features)

        x_tilde = g * sc_proj + (1.0 - g) * x
        return x_tilde


class TimeSeriesTransformer(nn.Module):
    """
    Transformer encoder used as temporal prediction engine.
    """

    def __init__(self, config: HybridTransformerConfig) -> None:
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

    def forward(self, x_tilde: torch.Tensor) -> torch.Tensor:
        """
        x_tilde: [batch, seq_len, d_features]
        returns: y_hat: [batch, 1]
        """
        x = self.input_proj(x_tilde)  # [batch, seq, d_model]
        x = self.positional_encoding(x)
        enc = self.encoder(x)  # [batch, seq, d_model]

        # Use last time step representation for prediction
        last = enc[:, -1, :]  # [batch, d_model]
        y_hat = self.output_head(last)  # [batch, 1]
        return y_hat


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class HybridLLMTransformer(nn.Module):
    """
    Full hybrid model:

        P̂_{t+1} = T( Fuse(X_{t-k:t}, L(N_{t-k:t})) )

    where Fuse is implemented by DynamicGatingFusion and T by TimeSeriesTransformer.
    """

    def __init__(
        self,
        config: HybridTransformerConfig,
        llm_generator: Optional[LLMSignalGenerator] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.llm_generator = llm_generator

        self.gating = DynamicGatingFusion(
            d_features=config.d_features,
            use_scalar_gate=config.use_scalar_gate,
        )
        self.transformer = TimeSeriesTransformer(config)

    def forward(
        self,
        x: torch.Tensor,  # [batch, seq_len, d_features]
        s: torch.Tensor,  # [batch, seq_len, 3]
        c: torch.Tensor,  # [batch, seq_len, 1]
    ) -> torch.Tensor:
        x_tilde = self.gating(x, s, c)  # [batch, seq, d_features]
        y_hat = self.transformer(x_tilde)  # [batch, 1]
        return y_hat

    @torch.no_grad()
    def generate_signals_from_texts(
        self,
        texts_window: List[List[str]],
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience helper: given a batch of text windows, call the LLM generator
        (if available) to produce (s, c) tensors suitable for forward().

        texts_window: list of length batch, each is list[str] length = seq_len.
        returns:
            s: [batch, seq_len, 3]
            c: [batch, seq_len, 1]
        """
        if self.llm_generator is None:
            raise RuntimeError("llm_generator is not set on HybridLLMTransformer.")

        batch_size = len(texts_window)
        seq_len = len(texts_window[0])

        s_list = []
        c_list = []
        for i in range(batch_size):
            s_seq = []
            c_seq = []
            for t in range(seq_len):
                s_t, c_t = self.llm_generator.generate_signal(texts_window[i][t])
                s_seq.append(s_t.unsqueeze(0))  # [1, 3]
                c_seq.append(torch.tensor([[c_t]], dtype=torch.float32))  # [1, 1]
            s_list.append(torch.cat(s_seq, dim=0).unsqueeze(0))  # [1, seq, 3]
            c_list.append(torch.cat(c_seq, dim=0).unsqueeze(0))  # [1, seq, 1]

        s = torch.cat(s_list, dim=0)
        c = torch.cat(c_list, dim=0)

        if device is not None:
            s = s.to(device)
            c = c.to(device)

        return s, c


__all__ = [
    "HybridTransformerConfig",
    "DynamicGatingFusion",
    "TimeSeriesTransformer",
    "PositionalEncoding",
    "HybridLLMTransformer",
]

