from __future__ import annotations

import argparse
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.synthetic_dataset import SyntheticMarketConfig, SyntheticMarketDataset
from models.llm_signal_generator import (
    SimulatedLLMSignalGenerator,
    SimulatedLLMConfig,
)
from models.hybrid_llm_transformer import (
    HybridTransformerConfig,
    HybridLLMTransformer,
)
from models.vanilla_transformer import (
    VanillaTransformerConfig,
    VanillaTimeSeriesTransformer,
)


def mse_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(y_hat, y)


def compute_metrics(y_hat: torch.Tensor, y: torch.Tensor) -> Tuple[float, float, float]:
    """
    Returns RMSE, MAE, R^2.
    """
    with torch.no_grad():
        mse = nn.functional.mse_loss(y_hat, y).item()
        rmse = mse ** 0.5
        mae = nn.functional.l1_loss(y_hat, y).item()

        y_mean = y.mean()
        ss_tot = torch.sum((y - y_mean) ** 2)
        ss_res = torch.sum((y - y_hat) ** 2)
        r2 = 1.0 - (ss_res / ss_tot)
        r2_float = float(r2.item())

    return float(rmse), float(mae), r2_float


def build_dataloaders(
    window_size: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    cfg = SyntheticMarketConfig(window_size=window_size)
    train_ds = SyntheticMarketDataset(cfg, split="train")
    val_ds = SyntheticMarketDataset(cfg, split="val")
    test_ds = SyntheticMarketDataset(cfg, split="test")

    # Infer feature dimension
    sample_x, _, _ = train_ds[0]
    d_features = sample_x.shape[-1]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, d_features


def train_epoch_hybrid(
    model: HybridLLMTransformer,
    llm_sim: SimulatedLLMSignalGenerator,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for x_window, texts_window, y in dataloader:
        x_window = x_window.to(device)  # [batch, seq, d_f]
        y = y.to(device)  # [batch, 1]

        # Build (s, c) tensors using simulated LLM
        batch_size, seq_len, _ = x_window.shape
        s_list = []
        c_list = []
        for i in range(batch_size):
            s_seq = []
            c_seq = []
            for t in range(seq_len):
                s_t, c_t = llm_sim.generate_signal(texts_window[i][t])
                s_seq.append(s_t.unsqueeze(0))  # [1, 3]
                c_seq.append(torch.tensor([[c_t]], dtype=torch.float32))  # [1, 1]
            s_list.append(torch.cat(s_seq, dim=0).unsqueeze(0))  # [1, seq, 3]
            c_list.append(torch.cat(c_seq, dim=0).unsqueeze(0))  # [1, seq, 1]

        s = torch.cat(s_list, dim=0).to(device)
        c = torch.cat(c_list, dim=0).to(device)

        optimizer.zero_grad()
        y_hat = model(x_window, s, c)
        loss = mse_loss(y_hat, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_hybrid(
    model: HybridLLMTransformer,
    llm_sim: SimulatedLLMSignalGenerator,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    all_y = []
    all_y_hat = []

    for x_window, texts_window, y in dataloader:
        x_window = x_window.to(device)
        y = y.to(device)

        batch_size, seq_len, _ = x_window.shape
        s_list = []
        c_list = []
        for i in range(batch_size):
            s_seq = []
            c_seq = []
            for t in range(seq_len):
                s_t, c_t = llm_sim.generate_signal(texts_window[i][t])
                s_seq.append(s_t.unsqueeze(0))
                c_seq.append(torch.tensor([[c_t]], dtype=torch.float32))
            s_list.append(torch.cat(s_seq, dim=0).unsqueeze(0))
            c_list.append(torch.cat(c_seq, dim=0).unsqueeze(0))

        s = torch.cat(s_list, dim=0).to(device)
        c = torch.cat(c_list, dim=0).to(device)

        y_hat = model(x_window, s, c)
        all_y.append(y)
        all_y_hat.append(y_hat)

    y_all = torch.cat(all_y, dim=0)
    y_hat_all = torch.cat(all_y_hat, dim=0)
    return compute_metrics(y_hat_all, y_all)


def train_epoch_vanilla(
    model: VanillaTimeSeriesTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for x_window, _, y in dataloader:
        x_window = x_window.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        y_hat = model(x_window)
        loss = mse_loss(y_hat, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_vanilla(
    model: VanillaTimeSeriesTransformer,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    all_y = []
    all_y_hat = []

    for x_window, _, y in dataloader:
        x_window = x_window.to(device)
        y = y.to(device)

        y_hat = model(x_window)
        all_y.append(y)
        all_y_hat.append(y_hat)

    y_all = torch.cat(all_y, dim=0)
    y_hat_all = torch.cat(all_y_hat, dim=0)
    return compute_metrics(y_hat_all, y_all)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid LLM-Transformer model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    train_loader, val_loader, test_loader, d_features = build_dataloaders(
        window_size=args.window_size,
        batch_size=args.batch_size,
    )

    # Hybrid model with simulated LLM
    hybrid_cfg = HybridTransformerConfig(
        d_features=d_features,
        window_size=args.window_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    )
    llm_sim = SimulatedLLMSignalGenerator(SimulatedLLMConfig())
    hybrid_model = HybridLLMTransformer(hybrid_cfg).to(device)
    optimizer_hybrid = torch.optim.Adam(hybrid_model.parameters(), lr=args.lr)

    # Vanilla baseline
    vanilla_cfg = VanillaTransformerConfig(
        d_features=d_features,
        window_size=args.window_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    )
    vanilla_model = VanillaTimeSeriesTransformer(vanilla_cfg).to(device)
    optimizer_vanilla = torch.optim.Adam(vanilla_model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss_h = train_epoch_hybrid(
            hybrid_model, llm_sim, train_loader, optimizer_hybrid, device
        )
        val_rmse_h, val_mae_h, val_r2_h = evaluate_hybrid(
            hybrid_model, llm_sim, val_loader, device
        )

        train_loss_v = train_epoch_vanilla(
            vanilla_model, train_loader, optimizer_vanilla, device
        )
        val_rmse_v, val_mae_v, val_r2_v = evaluate_vanilla(
            vanilla_model, val_loader, device
        )

        print(
            f"Epoch {epoch:03d} | Hybrid train_loss={train_loss_h:.4f} "
            f"val_RMSE={val_rmse_h:.4f} MAE={val_mae_h:.4f} R2={val_r2_h:.4f} | "
            f"Vanilla train_loss={train_loss_v:.4f} "
            f"val_RMSE={val_rmse_v:.4f} MAE={val_mae_v:.4f} R2={val_r2_v:.4f}"
        )

    # Final test evaluation
    test_rmse_h, test_mae_h, test_r2_h = evaluate_hybrid(
        hybrid_model, llm_sim, test_loader, device
    )
    test_rmse_v, test_mae_v, test_r2_v = evaluate_vanilla(
        vanilla_model, test_loader, device
    )

    print("\n=== Test set performance ===")
    print(
        f"Hybrid  : RMSE={test_rmse_h:.4f}, MAE={test_mae_h:.4f}, R2={test_r2_h:.4f}"
    )
    print(
        f"Vanilla : RMSE={test_rmse_v:.4f}, MAE={test_mae_v:.4f}, R2={test_r2_v:.4f}"
    )


if __name__ == "__main__":
    main()

