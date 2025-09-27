# DeepScalper Futures Trading

A faithful reproduction of DeepScalper: A Risk-Aware RL Framework to Capture Fleeting Intraday Trading Opportunities (Sun et al., arXiv:2201.09058v3) for Treasury futures trading with event features.

## Overview

This implementation focuses on Treasury futures trading using macro-level OHLCV data combined with economic events (FOMC meetings, Treasury auctions, economic indicators). The model uses a Branching Dueling Q-Network (BDQ) with hindsight rewards and auxiliary volatility prediction.

## Key Features

- **Event-Enhanced Trading**: Incorporates economic events, FOMC meetings, and Treasury auctions
- **Hindsight Rewards**: Multi-horizon hindsight bonuses during training
- **Risk-Aware**: Auxiliary volatility prediction head
- **Branching Actions**: Separate price and quantity decision heads
- **Comprehensive Baselines**: Traditional, ML, and RL baselines

## Data Requirements

### Treasury Futures Data
CSV with columns: `timestamp`, `open`, `high`, `low`, `close`, `volume`, `symbol`

### Event Data
CSV with columns: `timestamp`, `event_type`, `event_value`, `event_description`

Event types:
- `fomc_meeting`: Federal Open Market Committee meetings
- `treasury_auction`: Treasury security auctions
- `economic_indicator`: Key economic releases (CPI, GDP, etc.)

## Quick Start

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure data paths** in `config.yaml`

3. **Train the model**:
```bash
python -m src.train --config config.yaml
```

4. **Evaluate**:
```bash
python -m src.evaluate --config config.yaml --checkpoint checkpoints/best.ckpt
```

## Configuration

Key parameters in `config.yaml`:
- `data.symbols`: Target futures symbols
- `data.bar_size`: Bar frequency (default: 1min)
- `trading.max_position`: Maximum position size (default: 50)
- `trading.leverage`: Leverage factor (default: 5.0)
- `trading.commission_rate`: Commission rate (default: 3e-6 for bonds)
- `model.hindsight_horizons`: Hindsight horizons in minutes
- `model.hindsight_weights`: Hindsight reward weights

## Model Architecture

- **Macro Encoder**: MLP processing OHLCV + 11 technical indicators + event features
- **BDQ Network**: Branching Dueling Q-Network with separate price/quantity heads
- **Auxiliary Head**: Volatility prediction for risk awareness
- **Hindsight Rewards**: Multi-horizon future returns during training

## Baselines

- **Traditional**: Mean Reversion (MV), Time Series Momentum (TSM), Buy & Hold (BAH)
- **ML**: MLP, GRU, LightGBM price prediction
- **RL**: DQN, DeepScalper variants (no hindsight, no auxiliary)

## Metrics

- Total Return (TR)
- Sharpe Ratio (SR) 
- Calmar Ratio (CR)
- Sortino Ratio (SoR)
- Maximum Drawdown (MDD)
- Turnover and Exposure

## Paper Citation

```bibtex
@article{sun2022deepscalper,
  title={DeepScalper: A Risk-Aware RL Framework to Capture Fleeting Intraday Trading Opportunities},
  author={Sun, Zhengyu and Yang, Jie and Xu, Yifan and others},
  journal={arXiv preprint arXiv:2201.09058},
  year={2022}
}
```

## Known Deviations

- Uses macro-only mode with event features instead of LOB data
- Treasury futures focus instead of equity index futures
- Event-based feature engineering instead of micro-level LOB features
