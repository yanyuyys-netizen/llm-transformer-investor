from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from data.synthetic_dataset import SyntheticMarketConfig, SyntheticMarketDataset
from models.llm_signal_generator import SimulatedLLMSignalGenerator, SimulatedLLMConfig
from models.hybrid_llm_transformer import (
    HybridTransformerConfig,
    HybridLLMTransformer,
)


def extract_attention_weights(
    encoder_layer: nn.TransformerEncoderLayer,
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Run a single TransformerEncoderLayer and return attention weights.
    This uses the fact that MultiheadAttention can return attn_output_weights
    when need_weights=True.
    """
    # x: [batch, seq, d_model]
    # Clone module to avoid interfering with training
    sa = encoder_layer.self_attn

    # self-attention part
    attn_output, attn_weights = sa(
        x,
        x,
        x,
        need_weights=True,
        average_attn_weights=False,
    )  # attn_weights: [num_heads, batch, seq, seq]

    return attn_weights


def generate_attention_example() -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Produce a single batch example and return:
        attn_weights: [num_heads, batch, seq, seq]
        conf_mask: [batch, seq] (simulated confidence)
    """
    cfg = SyntheticMarketConfig(window_size=20)
    ds = SyntheticMarketDataset(cfg, split="test")
    x_window, texts_window, _ = ds[0]  # one sample

    d_features = x_window.shape[-1]
    hybrid_cfg = HybridTransformerConfig(
        d_features=d_features,
        window_size=cfg.window_size,
    )
    llm_sim = SimulatedLLMSignalGenerator(SimulatedLLMConfig())
    model = HybridLLMTransformer(hybrid_cfg)

    x = x_window.unsqueeze(0)  # [1, seq, d_features]

    # Build signals
    seq_len = x.shape[1]
    s_list = []
    c_list = []
    for t in range(seq_len):
        s_t, c_t = llm_sim.generate_signal(texts_window[t])
        s_list.append(s_t.unsqueeze(0))  # [1, 3]
        c_list.append(torch.tensor([[c_t]], dtype=torch.float32))  # [1, 1]
    s = torch.cat(s_list, dim=0).unsqueeze(0)  # [1, seq, 3]
    c = torch.cat(c_list, dim=0).unsqueeze(0)  # [1, seq, 1]

    # Forward through gating and first encoder layer to extract attention
    x_tilde = model.gating(x, s, c)
    x_proj = model.transformer.input_proj(x_tilde)
    x_pos = model.transformer.positional_encoding(x_proj)

    first_layer = model.transformer.encoder.layers[0]
    attn_weights = extract_attention_weights(first_layer, x_pos)

    conf_mask = c.squeeze(-1)  # [1, seq]
    return attn_weights, conf_mask


if __name__ == "__main__":
    attn, conf = generate_attention_example()
    print("Attention weights shape:", attn.shape)
    print("Confidence mask shape:", conf.shape)
    # 用户可自行将 attn[0,0] 和 conf[0] 保存为 numpy 并在 notebook 中画 heatmap。

