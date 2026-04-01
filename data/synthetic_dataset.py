import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticMarketConfig:
    """Configuration for synthetic market data generation."""

    num_steps: int = 3000
    seed: int = 42
    base_price: float = 390.0
    price_volatility: float = 251.0
    volume_mean: float = 5000.0
    volume_std: float = 1800.0
    window_size: int = 20


class SyntheticMarketDataset(Dataset):
    """
    Synthetic dataset loosely following the statistics in Table 2 of the paper.

    Each item is:
        X_window: Tensor[window_size, d_f]
        texts_window: List[str] length = window_size
        y_next_price: Tensor[1]
    """

    def __init__(
        self,
        config: SyntheticMarketConfig,
        split: str = "train",
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ) -> None:
        super().__init__()
        assert split in {"train", "val", "test"}
        assert 0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1

        self.config = config
        self.split = split

        (
            prices,
            opens,
            highs,
            lows,
            closes,
            volumes,
            feat1,
            feat2,
            feat3,
        ) = self._generate_series(config)

        self.features = np.stack(
            [prices, opens, highs, lows, closes, volumes, feat1, feat2, feat3],
            axis=-1,
        ).astype(np.float32)

        # Next-step target price (shifted)
        self.targets = np.roll(prices, -1).astype(np.float32)

        # Simple placeholder texts per time step
        self.texts: List[str] = self._generate_texts(prices)

        # Effective length where we can take full window and have next-step label
        max_index = config.num_steps - config.window_size - 1
        indices = np.arange(max_index + 1)

        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)

        if split == "train":
            self.indices = indices[:n_train]
        elif split == "val":
            self.indices = indices[n_train : n_train + n_val]
        else:
            self.indices = indices[n_train + n_val :]

    @staticmethod
    def _generate_series(
        config: SyntheticMarketConfig,
    ) -> Tuple[np.ndarray, ...]:
        rng = np.random.default_rng(config.seed)

        t = np.arange(config.num_steps)

        # Price series with trend + noise
        trend = config.base_price + 0.02 * t  # small upward trend
        seasonal = 10.0 * np.sin(2 * math.pi * t / 200.0)
        noise = rng.normal(0.0, config.price_volatility, size=config.num_steps)
        prices = trend + seasonal + 0.1 * noise

        # O/H/L/C around price with small deviations
        opens = prices + rng.normal(0.0, 0.5, size=config.num_steps)
        highs = prices + np.abs(rng.normal(0.0, 1.0, size=config.num_steps))
        lows = prices - np.abs(rng.normal(0.0, 1.0, size=config.num_steps))
        closes = prices + rng.normal(0.0, 0.5, size=config.num_steps)

        volumes = rng.normal(
            config.volume_mean, config.volume_std, size=config.num_steps
        )
        volumes = np.maximum(volumes, 0.0)

        feat1 = rng.normal(0.0038, 0.994, size=config.num_steps)
        feat2 = rng.normal(0.0099, 0.999, size=config.num_steps)
        feat3 = rng.normal(0.0117, 1.001, size=config.num_steps)

        return (
            prices,
            opens,
            highs,
            lows,
            closes,
            volumes,
            feat1,
            feat2,
            feat3,
        )

    @staticmethod
    def _generate_texts(prices: np.ndarray) -> List[str]:
        texts: List[str] = []
        for i in range(len(prices)):
            if i == 0:
                direction = "flat"
            else:
                delta = prices[i] - prices[i - 1]
                if delta > 0:
                    direction = "up"
                elif delta < 0:
                    direction = "down"
                else:
                    direction = "flat"
            texts.append(
                f"Synthetic financial news indicates {direction} movement around price {prices[i]:.2f}."
            )
        return texts

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, List[str], torch.Tensor]:
        start = int(self.indices[idx])
        end = start + self.config.window_size

        x_window = self.features[start:end]  # [window, d_f]
        y_next_price = self.targets[end]  # scalar

        texts_window = self.texts[start:end]

        x_tensor = torch.from_numpy(x_window)  # [window, d_f]
        y_tensor = torch.tensor([y_next_price], dtype=torch.float32)

        return x_tensor, texts_window, y_tensor


__all__ = ["SyntheticMarketConfig", "SyntheticMarketDataset"]

