# DeepScalper Model Card

## Model Overview

DeepScalper is a risk-aware reinforcement learning framework for intraday futures trading that combines macro-level market features with economic event information to make fine-grained trading decisions.

## Environment

### Trading Environment
- **Market**: Treasury futures (ZN, ZF, ZT, etc.)
- **Frequency**: Intraday minute bars
- **Episodes**: One trading day per episode
- **Position Management**: Daily flattening, no overnight positions
- **Leverage**: 5x maximum leverage
- **Position Limits**: ±50 units maximum position

### State Space
- **Macro Features**: OHLCV + 11 technical indicators
- **Event Features**: Economic events, FOMC meetings, Treasury auctions
- **Private State**: Current position, cash, remaining time fraction

### Action Space
- **Price Branch**: Discrete relative price levels around mid/close
- **Quantity Branch**: Discrete quantity proportions up to max position step
- **Joint Action**: Limit order tuple (price_target, ±quantity_target)

## Objectives

### Primary Objective
Maximize risk-adjusted returns through:
- **Base P&L Reward**: `r_t = (p_{t+1}^c - p_t^c) * pos_t - δ * p_t^c * |pos_t - pos_{t-1}|`
- **Hindsight Bonus** (training only): `r_t^hind = r_t + w * (p_{t+h}^c - p_t^c) * pos_t`

### Auxiliary Objectives
- **Volatility Prediction**: MSE loss on short-horizon return variance
- **Risk Awareness**: Auxiliary head predicting market volatility

## Loss Functions

### Main Loss
```
L = L_Q + η * L_vol
```

Where:
- `L_Q`: Q-learning TD loss for both price and quantity branches
- `L_vol`: Volatility prediction MSE loss
- `η`: Auxiliary loss weight (0.5 or 1.0)

### Hindsight Rewards
Multi-horizon future returns with weights:
- Horizons: {30, 60, 90, 120, 150, 180} minutes
- Weights: {1e-3, 5e-3, 1e-2, 5e-2, 1e-1}

## Assumptions

### Market Assumptions
- **Execution**: Simple limit order matching
- **Costs**: Commission rate 3×10⁻⁶ for bond futures
- **Slippage**: Minimal for liquid Treasury futures
- **Liquidity**: Sufficient for position sizes up to 50 units

### Data Assumptions
- **Quality**: Clean OHLCV data with proper timestamps
- **Events**: Accurate economic event timestamps
- **Completeness**: No major data gaps during trading hours
- **Latency**: Event data available with minimal delay

## Hyperparameters

### Network Architecture
- **Hidden Dimensions**: {32, 64, 128}
- **Activations**: ReLU
- **Dropout**: 0.1-0.3
- **LSTM Hidden**: 64-128

### Training
- **Optimizer**: Adam
- **Learning Rate**: 1e-5 to 1e-3
- **Batch Size**: 32-128
- **Target Update**: Polyak averaging (τ=0.005) or periodic hard update
- **Exploration**: ε-greedy with annealing

### Replay Buffer
- **Type**: Prioritized Experience Replay
- **Size**: 100,000-1,000,000 transitions
- **Alpha**: 0.6 (prioritization strength)
- **Beta**: 0.4-1.0 (importance sampling correction)

## Limitations

### Model Limitations
- **Macro-Only**: No micro-level order book data
- **Event Dependency**: Performance depends on event data quality
- **Single Asset**: No cross-asset or portfolio optimization
- **Intraday Only**: No overnight position management

### Market Limitations
- **Regime Changes**: May not adapt to structural market changes
- **Event Timing**: Assumes events are known in advance
- **Liquidity**: Assumes sufficient liquidity for target position sizes
- **Costs**: Simplified cost model may not capture all trading costs

### Data Limitations
- **Event Accuracy**: Economic event timestamps may have errors
- **Feature Engineering**: Manual feature selection may miss important patterns
- **Lookback**: Limited historical context in state representation
- **Normalization**: Rolling normalization may not handle regime changes

## Performance Metrics

### Risk-Adjusted Returns
- **Sharpe Ratio**: Mean return / standard deviation
- **Sortino Ratio**: Mean return / downside deviation  
- **Calmar Ratio**: Mean return / maximum drawdown

### Risk Metrics
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Value at Risk**: 95% VaR of daily returns
- **Exposure**: Average absolute position size

### Trading Metrics
- **Hit Rate**: Percentage of profitable trades
- **Turnover**: Average position changes per period
- **Transaction Costs**: Total trading costs as % of returns

## Evaluation Protocol

### Data Splits
- **Training**: 70% of data (chronological)
- **Validation**: 15% of data
- **Testing**: 15% of data

### Evaluation Metrics
- **Out-of-Sample**: Test set performance only
- **Multiple Seeds**: 5 random seeds for statistical significance
- **Ablation Studies**: Component importance analysis

### Baseline Comparisons
- **Traditional**: Mean reversion, momentum, buy-and-hold
- **ML**: Linear models, tree-based, neural networks
- **RL**: DQN, DeepScalper variants

## Reproducibility

### Random Seeds
- **Training**: Fixed seeds for reproducibility
- **Data**: Deterministic train/val/test splits
- **Environment**: Fixed random seeds for evaluation

### Dependencies
- **PyTorch**: 1.12+ for neural networks
- **Gymnasium**: 0.28+ for RL environment
- **Pandas**: 1.5+ for data processing
- **NumPy**: 1.21+ for numerical operations

### Hardware
- **GPU**: CUDA-compatible GPU recommended
- **Memory**: 16GB+ RAM for large datasets
- **Storage**: SSD recommended for data loading
