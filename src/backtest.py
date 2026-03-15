"""
Backtesting system for DeepScalper Treasury futures trading.

Implements vectorized backtesting with daily position flattening,
transaction cost modeling, and comprehensive performance metrics.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from .costs import CostModel
from .metrics import calculate_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Results from backtesting."""
    returns: np.ndarray
    positions: np.ndarray
    portfolio_values: np.ndarray
    metrics: Dict[str, float]
    trades: List[Dict[str, Any]]
    daily_returns: np.ndarray
    timestamps: pd.DatetimeIndex


class Backtester:
    """
    Vectorized backtesting system for Treasury futures trading.
    
    Implements efficient backtesting with:
    - Daily position flattening
    - Transaction cost modeling
    - Risk management
    - Performance attribution
    """
    
    def __init__(self, 
                 config: Dict,
                 cost_model: Optional[CostModel] = None):
        """
        Initialize backtester.
        
        Args:
            config: Configuration dictionary
            cost_model: Cost model for transaction costs
        """
        self.config = config
        self.trading_config = config['trading']
        self.cost_model = cost_model or CostModel(self.trading_config)
        
        # Trading parameters
        self.max_position = self.trading_config['max_position']
        self.leverage = self.trading_config['leverage']
        self.initial_cash = self.trading_config['initial_cash']
        self.flatten_at_close = self.trading_config['flatten_at_close']
        
        # Backtesting state
        self.current_position = 0.0
        self.current_cash = self.initial_cash
        self.portfolio_value = self.initial_cash
        
        logger.info(f"Initialized backtester: max_position={self.max_position}, "
                   f"leverage={self.leverage}, initial_cash={self.initial_cash}")
    
    def run_backtest(self, 
                    data: pd.DataFrame,
                    model: Any,
                    use_hindsight: bool = False) -> BacktestResult:
        """
        Run backtest on a model.
        
        Args:
            data: Market data with OHLCV and features
            model: Trading model (DeepScalper, baseline, etc.)
            use_hindsight: Whether to use hindsight rewards (training only)
            
        Returns:
            Backtest results
        """
        logger.info(f"Starting backtest: {len(data)} data points")
        
        # Initialize results
        returns = np.zeros(len(data))
        positions = np.zeros(len(data))
        portfolio_values = np.zeros(len(data))
        trades = []
        
        # Reset state
        self.current_position = 0.0
        self.current_cash = self.initial_cash
        self.portfolio_value = self.initial_cash
        self.data_for_return = data
        
        # Process each timestep
        for i in range(len(data)):
            current_row = data.iloc[i]
            current_price = current_row['close']
            
            # Get model prediction
            if hasattr(model, 'get_action'):
                # RL model
                action = self._get_rl_action(model, data, i)
            else:
                # Traditional/ML model
                action = self._get_baseline_action(model, data, i)
            
            # Execute trade
            trade_result = self._execute_trade(action, current_price, i)
            
            # Update state
            self._update_state(trade_result, current_price)
            
            # Store results
            returns[i] = trade_result['return']
            positions[i] = self.current_position
            portfolio_values[i] = self.portfolio_value
            
            if trade_result['executed']:
                trades.append(trade_result)
        
        # Calculate daily returns
        daily_returns = self._calculate_daily_returns(returns, data)
        
        # Calculate metrics
        metrics = calculate_metrics(returns, portfolio_values, daily_returns)
        
        # Create result
        result = BacktestResult(
            returns=returns,
            positions=positions,
            portfolio_values=portfolio_values,
            metrics=metrics,
            trades=trades,
            daily_returns=daily_returns,
            timestamps=data['timestamp'] if 'timestamp' in data.columns else pd.date_range(start='2023-01-01', periods=len(data), freq='1min')
        )
        
        logger.info(f"Backtest completed: {len(trades)} trades, "
                   f"final value: ${self.portfolio_value:.2f}")
        
        return result
    
    def _get_rl_action(self, model: Any, data: pd.DataFrame, timestep: int) -> Dict[str, Any]:
        """Get action from RL model."""
        # Prepare features
        current_row = data.iloc[timestep]
        market_features = self._extract_market_features(current_row)
        event_features = self._extract_event_features(current_row)
        
        # Get model action
        with torch.no_grad():
            if hasattr(model, 'get_action'):
                price_action, quantity_action = model.get_action(
                    market_features, event_features
                )
            else:
                # Fallback for other RL models
                price_action = torch.randint(0, 21, (1,))
                quantity_action = torch.randint(0, 11, (1,))
        
        return {
            'price_action': price_action.item(),
            'quantity_action': quantity_action.item(),
            'type': 'rl'
        }
    
    def _get_baseline_action(self, model: Any, data: pd.DataFrame, timestep: int) -> Dict[str, Any]:
        """Get action from baseline model."""
        # Get position recommendation
        if hasattr(model, 'get_positions'):
            positions = model.get_positions(data.iloc[:timestep+1])
            target_position = positions[-1] if len(positions) > 0 else 0.0
        else:
            target_position = 0.0
        
        # Calculate position change
        position_change = target_position - self.current_position
        
        return {
            'target_position': target_position,
            'position_change': position_change,
            'type': 'baseline'
        }
    
    def _extract_market_features(self, row: pd.Series) -> torch.Tensor:
        """Extract market features for model input."""
        # Get OHLCV and technical indicators
        feature_cols = ['open', 'high', 'low', 'close', 'volume']
        feature_cols.extend([col for col in row.index if col.startswith(('z', 'ma_', 'rsi_', 'bb_'))])
        
        features = []
        for col in feature_cols:
            if col in row.index:
                features.append(row[col])
        
        return torch.FloatTensor(features).unsqueeze(0)
    
    def _extract_event_features(self, row: pd.Series) -> Optional[torch.Tensor]:
        """Extract event features for model input."""
        # Get event features
        event_cols = [col for col in row.index if any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )]
        
        if not event_cols:
            return None
        
        features = []
        for col in event_cols:
            if col in row.index:
                features.append(row[col])
        
        return torch.FloatTensor(features).unsqueeze(0)
    
    def _execute_trade(self, action: Dict[str, Any], price: float, timestep: int) -> Dict[str, Any]:
        """Execute trade based on action."""
        if action['type'] == 'rl':
            return self._execute_rl_trade(action, price, timestep)
        else:
            return self._execute_baseline_trade(action, price, timestep)
    
    def _execute_rl_trade(self, action: Dict[str, Any], price: float, timestep: int) -> Dict[str, Any]:
        """Execute RL trade."""
        # Decode action to position change
        price_action = action['price_action']
        quantity_action = action['quantity_action']
        
        # Convert to position change
        if quantity_action == 0:
            position_change = 0.0
        else:
            # Map quantity action to position change
            quantity_ratio = (quantity_action - 1) / 10.0  # 0 to 1
            max_change = self.max_position * 0.1  # 10% of max position per trade
            position_change = quantity_ratio * max_change
        
        # Apply price action as direction
        if price_action < 10:  # Buy
            position_change = abs(position_change)
        elif price_action > 10:  # Sell
            position_change = -abs(position_change)
        else:  # Hold
            position_change = 0.0
        
        return self._execute_position_change(position_change, price, timestep)
    
    def _execute_baseline_trade(self, action: Dict[str, Any], price: float, timestep: int) -> Dict[str, Any]:
        """Execute baseline trade."""
        position_change = action['position_change']
        return self._execute_position_change(position_change, price, timestep)
    
    def _execute_position_change(self, position_change: float, price: float, timestep: int) -> Dict[str, Any]:
        """Execute position change with cost modeling."""
        # Calculate new position
        new_position = self.current_position + position_change
        
        # Apply position limits
        new_position = np.clip(new_position, -self.max_position, self.max_position)
        actual_change = new_position - self.current_position
        
        # Calculate costs
        cost = 0.0
        if actual_change != 0:
            cost = self.cost_model.calculate_cost(actual_change, price, self.current_position)
        
        # Calculate return
        prev_price = self._get_previous_price(timestep, self.data_for_return)
        position_return = self.current_position * (price - prev_price) / prev_price
        net_return = position_return - cost
        
        # Update position
        self.current_position = new_position
        self.current_cash -= actual_change * price + cost
        
        return {
            'executed': actual_change != 0,
            'position_change': actual_change,
            'new_position': new_position,
            'cost': cost,
            'return': net_return,
            'price': price,
            'timestep': timestep
        }
    
    def _get_previous_price(self, timestep: int, data: pd.DataFrame) -> float:
        """Get previous price for return calculation."""
        if timestep == 0:
            return data.iloc[0]['close']
        else:
            return data.iloc[timestep - 1]['close']
    
    def _update_state(self, trade_result: Dict[str, Any], price: float):
        """Update backtesting state."""
        # Update portfolio value
        self.portfolio_value = self.current_cash + self.current_position * price
        
        # Daily flattening check
        if self.flatten_at_close and self._is_end_of_day(trade_result['timestep']):
            if self.current_position != 0:
                # Flatten position
                flatten_cost = self.cost_model.calculate_cost(-self.current_position, price, self.current_position)
                self.current_cash -= self.current_position * price + flatten_cost
                self.current_position = 0.0
                self.portfolio_value = self.current_cash
    
    def _is_end_of_day(self, timestep: int) -> bool:
        """Check if it's end of trading day."""
        # Simplified: assume end of day every 390 minutes (6.5 hours)
        return (timestep + 1) % 390 == 0
    
    def _calculate_daily_returns(self, returns: np.ndarray, data: pd.DataFrame) -> np.ndarray:
        """Calculate daily returns from intraday returns."""
        if 'timestamp' in data.columns:
            # Group by date
            data['date'] = pd.to_datetime(data['timestamp']).dt.date
            daily_returns = data.groupby('date')['close'].apply(lambda x: (x.iloc[-1] - x.iloc[0]) / x.iloc[0])
        else:
            # Simplified: assume 390 minutes per day
            daily_returns = []
            for i in range(0, len(returns), 390):
                day_returns = returns[i:i+390]
                daily_return = np.sum(day_returns)
                daily_returns.append(daily_return)
            daily_returns = np.array(daily_returns)
        
        return daily_returns


def run_backtest_comparison(data: pd.DataFrame, 
                           models: Dict[str, Any],
                           config: Dict) -> Dict[str, BacktestResult]:
    """
    Run backtest comparison across multiple models.
    
    Args:
        data: Market data
        models: Dictionary of model name -> model
        config: Configuration dictionary
        
    Returns:
        Dictionary of model name -> backtest results
    """
    logger.info(f"Running backtest comparison for {len(models)} models")
    
    results = {}
    backtester = Backtester(config)
    
    for model_name, model in models.items():
        logger.info(f"Backtesting {model_name}")
        
        try:
            result = backtester.run_backtest(data, model)
            results[model_name] = result
            
            logger.info(f"{model_name} - Final value: ${result.portfolio_values[-1]:.2f}, "
                       f"Sharpe: {result.metrics['sharpe_ratio']:.3f}")
            
        except Exception as e:
            logger.error(f"Error backtesting {model_name}: {e}")
            results[model_name] = None
    
    return results


def create_backtest_report(results: Dict[str, BacktestResult]) -> pd.DataFrame:
    """
    Create comparison report from backtest results.
    
    Args:
        results: Dictionary of model name -> backtest results
        
    Returns:
        DataFrame with comparison metrics
    """
    report_data = []
    
    for model_name, result in results.items():
        if result is None:
            continue
        
        metrics = result.metrics
        report_data.append({
            'Model': model_name,
            'Total Return': f"{metrics['total_return']:.2%}",
            'Sharpe Ratio': f"{metrics['sharpe_ratio']:.3f}",
            'Sortino Ratio': f"{metrics['sortino_ratio']:.3f}",
            'Calmar Ratio': f"{metrics['calmar_ratio']:.3f}",
            'Max Drawdown': f"{metrics['max_drawdown']:.2%}",
            'Volatility': f"{metrics['volatility']:.2%}",
            'Hit Rate': f"{metrics['hit_rate']:.2%}",
            'Turnover': f"{metrics['turnover']:.2f}",
            'Final Value': f"${result.portfolio_values[-1]:,.2f}"
        })
    
    return pd.DataFrame(report_data)


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create sample data
    sample_data = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01', periods=1000, freq='1min'),
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000)
    })
    
    # Add technical indicators
    sample_data['zclose'] = sample_data['close'].pct_change()
    sample_data['ma_5'] = sample_data['close'].rolling(5).mean()
    
    # Test backtester
    backtester = Backtester(config)
    
    # Create dummy model
    class DummyModel:
        def get_action(self, market_features, event_features):
            return torch.randint(0, 21, (1,)), torch.randint(0, 11, (1,))
    
    dummy_model = DummyModel()
    result = backtester.run_backtest(sample_data, dummy_model)
    
    print(f"Backtest completed:")
    print(f"  Final value: ${result.portfolio_values[-1]:.2f}")
    print(f"  Total return: {result.metrics['total_return']:.2%}")
    print(f"  Sharpe ratio: {result.metrics['sharpe_ratio']:.3f}")
    print(f"  Number of trades: {len(result.trades)}")
