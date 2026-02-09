# Architecture

## End-to-end pipeline

```mermaid
flowchart TD
  A[Load TXF_60.csv] --> B[Feature Engineering]
  B --> C[Base Backtest]
  C --> D[Trade Labeling<br/>MAE/MFE]
  D --> E[Merge Entry-time Features]
  E --> F[Walk-forward Splits<br/>Expanding window]
  F --> G1[Model 1: EV_ATR<br/>GradientBoostingRegressor]
  F --> G2[Model 2: MAE_ATR<br/>GradientBoostingRegressor]
  G1 --> H[OOF Predictions]
  G2 --> H
  H --> I[ML Plan Builder<br/>dir/size/stop]
  I --> J[Overlay Backtest]
  J --> K[Equity / Drawdown / Summary]
```

## Key design choices

- **Permutation Entropy (PE) filter**: gates participation to reduce exposure during high-randomness regimes.
- **Walk-forward evaluation**: expanding training window; 3-month test blocks; 3-month step.
- **Targets normalized by ATR**: stabilizes scale across volatility regimes:
  - `EV_ATR = Net_PnL / ATR`
  - `MAE_ATR = MAE / ATR`
- **Discrete sizing**: position size snaps to `{0.25, 0.5, ..., 2.0}` (big/mini contract equivalence handled).
- **Overlay execution**: ML is applied only at **entry** (direction/size/stop), not continuously intratrade.

## Data contract

`data/TXF_60.csv` is expected to include at least:
- `DateTime` or `time`
- `open`, `high`, `low`, `close`
- `Volume`
