## Hybrid LLM–Transformer for Stock Price Forecasting

This project is a PyTorch implementation of the hybrid LLM–Transformer architecture described in the paper **“Improving Financial Forecasting with a Synergistic LLM-Transformer Architecture: A Hybrid Approach to Stock Price Prediction”**.

It uses:

- A **synthetic stock market dataset** approximating the paper’s statistics.
- An **LLM signal generator** that produces directional market movement signals (up / down / flat) and confidence scores.
- A **dynamic gating fusion layer** to combine numerical features and LLM signals.
- A **Transformer-based prediction engine** for next-step price forecasting.
- A **Vanilla Transformer baseline** for ablation comparison.

### 1. Environment

- Python 3.9+ recommended
- Install dependencies:

```bash
pip install torch numpy requests
```

If you want to call a real OpenAI-compatible LLM (for `RealLLMSignalGenerator`), also configure:

- Environment variable `OPENAI_API_KEY` with your API key.

### 2. Data

Synthetic time series and placeholder news text are generated in:

- `data/synthetic_dataset.py`
  - `SyntheticMarketConfig`: controls length, volatility, window size, etc.
  - `SyntheticMarketDataset`: returns `(X_window, texts_window, y_next_price)` suitable for time-series models.

### 3. Models

- `models/llm_signal_generator.py`
  - `LLMSignalGenerator`: abstract interface `generate_signal(text) -> (s_one_hot, c)`.
  - `RealLLMSignalGenerator`: wraps an OpenAI-compatible Chat Completions API, returning direction + confidence.
  - `SimulatedLLMSignalGenerator`: generates synthetic `(s_t, c_t)` signals without external API calls.

- `models/hybrid_llm_transformer.py`
  - `DynamicGatingFusion`: implements the gating equations in the paper, fusing `X_i` with `(s_i, c_i)`.
  - `TimeSeriesTransformer`: Transformer encoder used as temporal prediction engine.
  - `HybridLLMTransformer`: end-to-end hybrid model combining gating and Transformer.

- `models/vanilla_transformer.py`
  - `VanillaTimeSeriesTransformer`: baseline Transformer that uses only numerical features `X_i`.

### 4. Training & Evaluation

The main training script is:

- `training/train_hybrid.py`

Run (with simulated LLM signals):

```bash
python -m training.train_hybrid --epochs 10 --batch_size 64 --window_size 20
```

This script:

- Builds synthetic train/val/test splits.
- Trains both:
  - **Hybrid LLM–Transformer** (with `SimulatedLLMSignalGenerator`).
  - **Vanilla Transformer** baseline.
- Reports:
  - MSE-based training loss.
  - RMSE / MAE / R² on validation and test sets for both models.

If you want to plug in a real LLM for signals:

- Instantiate `RealLLMSignalGenerator` and pass it into `HybridLLMTransformer` (or reuse the helper methods you prefer).
- Make sure `OPENAI_API_KEY` is set and that you understand the cost/latency of external API calls.

### 5. Attention & Robustness Visualization

- `training/visualization.py` gives a minimal example of extracting attention weights from the first Transformer encoder layer and aligning them with simulated confidence scores.
  - Run:

```bash
python -m training.visualization
```

It prints the shapes of attention weights and confidence masks; you can then export them (e.g. to NumPy) and visualize heat-maps in a notebook or plotting script.

For noise-robustness experiments similar to the paper:

- You can extend `SyntheticMarketDataset` or the training loop to add Gaussian noise to numerical features and re-run `train_hybrid.py`, logging RMSE vs. noise level.

### 6. Project Structure

- `data/`
  - `synthetic_dataset.py`
- `models/`
  - `llm_signal_generator.py`
  - `hybrid_llm_transformer.py`
  - `vanilla_transformer.py`
- `training/`
  - `train_hybrid.py`
  - `visualization.py`
- `README.md`

This structure should be a solid starting point for reproducing and extending the hybrid LLM–Transformer model from the paper, as well as adapting it to real financial datasets and LLM APIs.

