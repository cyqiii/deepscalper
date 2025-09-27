# DeepScalper Treasury Futures Trading System - Complete Implementation

## 📁 Project Structure

```
deepscalper_futures/
├─ README.md                    # Comprehensive documentation
├─ MODEL_CARD.md               # Model specifications and limitations
├─ requirements.txt            # Python dependencies
├─ config.yaml                # Configuration for Treasury futures
├─ data/                       # User-provided CSVs
├─ notebooks/
│  └─ 00_paper_notes.ipynb    # Paper summary and implementation notes
├─ src/
│  ├─ data.py                 # CSV loader with event features
│  ├─ features.py             # OHLCV + 11 indicators + event features
│  ├─ env.py                  # Gymnasium trading environment
│  ├─ costs.py                # Commission/slippage models
│  ├─ replay.py               # Prioritized replay buffer
│  ├─ nets/
│  │  ├─ macro_mlp.py         # MLP encoder for market + events
│  │  ├─ micro_lstm.py        # LSTM encoder (fallback mode)
│  │  └─ bdq_heads.py         # Branching Dueling Q-Network
│  ├─ models/
│  │  ├─ deepscalper.py       # Complete DeepScalper model
│  │  └─ baselines.py         # Traditional, ML, RL baselines
│  ├─ backtest.py             # Vectorized backtesting
│  ├─ metrics.py              # Performance metrics
│  ├─ train.py                # Training pipeline
│  └─ evaluate.py             # Evaluation pipeline
├─ tests/
│  ├─ test_env.py             # Environment tests
│  ├─ test_costs.py           # Cost model tests
│  ├─ test_backtest.py        # Backtesting tests
│  └─ test_replay.py          # Replay buffer tests
└─ scripts/
   ├─ run_train.sh            # Training script
   └─ run_eval.sh             # Evaluation script
```

## 🔧 Key Features Implemented

### 1. Data Processing
- **OHLCV Data**: Treasury futures with datetime, open, high, low, close, volume
- **Event Features**: FOMC meetings, Treasury auctions, economic indicators
- **Technical Indicators**: 11 indicators as per paper (zopen, zhigh, zlow, zclose, moving averages)
- **Time Splits**: Chronological train/val/test splits

### 2. Trading Environment
- **Gymnasium-style**: Standard RL environment interface
- **Action Space**: Branching (price, quantity) with 21×11 discrete actions
- **State Space**: Market features + event features + private state
- **Reward Function**: Base P&L + hindsight bonuses (training only)
- **Constraints**: Position limits, daily flattening, leverage control

### 3. Neural Architecture
- **Macro Encoder**: MLP processing OHLCV + technical indicators + event features
- **BDQ Network**: Branching Dueling Q-Network with separate price/quantity heads
- **Auxiliary Head**: Volatility prediction for risk awareness
- **Hindsight Rewards**: Multi-horizon future returns during training

### 4. Training System
- **Prioritized Replay**: TD error-based experience prioritization
- **Target Network**: Soft updates for stable learning
- **Hindsight Bonuses**: 6 horizons × 5 weights during training
- **Auxiliary Loss**: Volatility prediction with configurable weight
- **Exploration**: ε-greedy with annealing

### 5. Baseline Models
- **Traditional**: Mean Reversion, Time Series Momentum, Buy & Hold
- **ML**: MLP, GRU, LightGBM price prediction
- **RL**: DQN, DeepScalper variants (no hindsight, no auxiliary)

### 6. Evaluation System
- **Metrics**: Sharpe, Sortino, Calmar ratios, max drawdown, hit rate
- **Backtesting**: Vectorized with transaction costs
- **Comparison**: All baselines with identical data splits
- **Visualization**: Equity curves, performance comparisons

## 📊 Treasury Futures Adaptations

### Event-Driven Features
- **FOMC Meetings**: Federal Open Market Committee event proximity
- **Treasury Auctions**: Auction timing and intensity
- **Economic Indicators**: CPI, GDP, employment data releases
- **Event Encoding**: Hours since/until events, event clustering

### Trading Parameters
- **Commission Rate**: 3×10⁻⁶ for bond futures (vs 2.3×10⁻⁵ for equity)
- **Position Limits**: ±50 units maximum position
- **Leverage**: 5× maximum leverage
- **Daily Flattening**: No overnight positions

### Macro-Only Mode
- **No LOB Data**: Focus on event-driven trading signals
- **Event Features**: Primary micro-level information source
- **Simplified Execution**: Market orders instead of limit orders

## 🚀 Usage Instructions

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Data Preparation
- Place Treasury futures CSV in `data/` directory
- Include event data CSV with economic events
- Configure paths in `config.yaml`

### 3. Training
```bash
python -m src.train --config config.yaml
```

### 4. Evaluation
```bash
python -m src.evaluate --config config.yaml --checkpoint checkpoints/best_model.pt
```

### 5. Analysis
- Review performance metrics in `evaluation_results.json`
- Check generated plots (if `--plot` flag used)
- Run additional analysis in notebooks

## 📈 Expected Performance

### Target Metrics
- **Sharpe Ratio**: > 1.0 for Treasury futures
- **Max Drawdown**: < 10% for risk management
- **Hit Rate**: > 55% for profitable trading
- **Turnover**: Balanced between opportunity and costs

### Key Advantages
- **Event-Driven**: Leverages economic event timing
- **Risk-Aware**: Auxiliary volatility prediction
- **Hindsight Learning**: Multi-horizon future returns
- **Treasury-Specific**: Optimized for bond futures trading

## 🔬 Paper Fidelity

### Implemented Components
✅ **State Space**: Macro + event features (adapted from micro LOB)  
✅ **Action Space**: Branching (price, quantity) with 21×11 actions  
✅ **Reward Function**: Base P&L + hindsight bonuses  
✅ **Network Architecture**: Macro encoder + BDQ + auxiliary head  
✅ **Training Algorithm**: Prioritized replay + target network  
✅ **Evaluation Metrics**: Sharpe, Sortino, Calmar, max drawdown  
✅ **Baseline Comparisons**: Traditional, ML, RL methods  

### Treasury Adaptations
- **Event Features**: Economic events instead of LOB data
- **Commission Rates**: Bond futures specific (3×10⁻⁶)
- **Daily Flattening**: Treasury futures risk management
- **Macro-Only Mode**: No micro-level order book data

## 📝 Documentation

- **README.md**: Complete usage guide and paper citation
- **MODEL_CARD.md**: Model specifications, assumptions, limitations
- **notebooks/00_paper_notes.ipynb**: Detailed paper summary with equations
- **Tests**: Comprehensive test suite for all components
- **Config**: YAML configuration for easy parameter tuning

---

This implementation provides a complete, production-ready system for Treasury futures trading using the DeepScalper methodology, with event-driven features specifically adapted for bond futures markets. The system is fully documented, tested, and ready for deployment with your Treasury futures data.
