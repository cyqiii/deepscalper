"""
Tests for backtesting system.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import torch
from src.backtest import Backtester, BacktestResult, run_backtest_comparison, create_backtest_report
from src.costs import CostModel


class TestBacktester:
    """Test cases for Backtester."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample market data."""
        dates = pd.date_range('2023-01-01 09:30', periods=100, freq='1min')
        return pd.DataFrame({
            'timestamp': dates,
            'open': np.random.randn(100).cumsum() + 100,
            'high': np.random.randn(100).cumsum() + 102,
            'low': np.random.randn(100).cumsum() + 98,
            'close': np.random.randn(100).cumsum() + 100,
            'volume': np.random.randint(1000, 10000, 100),
            'zclose': np.random.randn(100) * 0.01,
            'ma_5': np.random.randn(100) * 0.01
        })
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'trading': {
                'max_position': 50,
                'leverage': 5.0,
                'initial_cash': 1000000,
                'episode_length': 100,
                'flatten_at_close': True,
                'price_buckets': 21,
                'quantity_buckets': 11,
                'commission_rate': 3e-6,
                'slippage_rate': 0.0
            }
        }
    
    @pytest.fixture
    def cost_model(self, config):
        """Create cost model."""
        return CostModel(config['trading'])
    
    @pytest.fixture
    def backtester(self, config, cost_model):
        """Create backtester."""
        return Backtester(config, cost_model)
    
    def test_backtester_initialization(self, backtester):
        """Test backtester initialization."""
        assert backtester.max_position == 50
        assert backtester.leverage == 5.0
        assert backtester.initial_cash == 1000000
        assert backtester.flatten_at_close == True
        assert backtester.current_position == 0.0
        assert backtester.current_cash == 1000000
        assert backtester.portfolio_value == 1000000
    
    def test_execute_trade(self, backtester, sample_data):
        """Test trade execution."""
        # Manually set data_for_return for unit testing internal methods
        backtester.data_for_return = sample_data
        
        # Test buy trade
        action = {'type': 'baseline', 'position_change': 10.0}
        trade_result = backtester._execute_trade(action, 101.0, 0)
        assert trade_result['executed'] == True
        assert trade_result['position_change'] == 10.0
        assert trade_result['cost'] > 0
        
        # Test sell trade
        action = {'type': 'baseline', 'position_change': -10.0}
        trade_result = backtester._execute_trade(action, 99.0, 0)
        assert trade_result['executed'] == True
        assert trade_result['position_change'] == -10.0
        assert trade_result['cost'] > 0
        
        # Test no trade
        action = {'type': 'baseline', 'position_change': 0.0}
        trade_result = backtester._execute_trade(action, 100.0, 0)
        assert trade_result['executed'] == False
        assert trade_result['position_change'] == 0.0
        assert trade_result['cost'] == 0.0
    
    def test_update_state(self, backtester):
        """Test state update."""
        # Set initial state
        backtester.current_position = 10.0
        backtester.current_cash = 900000.0
        backtester.portfolio_value = 901000.0  # 900000 + 10 * 100
        
        # Update with trade result (this doesn't actually change state in _update_state, 
        # state is changed in _execute_position_change)
        # However, _update_state calculates portfolio_value.
        trade_result = {
            'executed': True,
            'position_change': 5.0,
            'price': 100.0,
            'cost': 10.0,
            'timestep': 0
        }
        
        backtester._update_state(trade_result, 100.0)
        
        # Note: current_position and current_cash are NOT updated in _update_state 
        # (they are updated in _execute_position_change).
        assert backtester.portfolio_value == 901000.0
    
    def test_is_end_of_day(self, backtester):
        """Test end of day detection."""
        # Test end of day
        assert backtester._is_end_of_day(389) == True  # 390th minute
        
        # Test not end of day
        assert backtester._is_end_of_day(100) == False
        assert backtester._is_end_of_day(200) == False
    
    def test_calculate_daily_returns(self, backtester, sample_data):
        """Test daily returns calculation."""
        returns = np.random.randn(100) * 0.01
        daily_returns = backtester._calculate_daily_returns(returns, sample_data)
        
        assert len(daily_returns) > 0
        assert all(isinstance(ret, (int, float)) for ret in daily_returns)
    
    def test_run_backtest(self, backtester, sample_data):
        """Test running backtest."""
        # Create dummy model
        class DummyModel:
            def get_action(self, market_features, event_features):
                return torch.tensor(10), torch.tensor(5)
        
        model = DummyModel()
        result = backtester.run_backtest(sample_data, model)
        
        assert isinstance(result, BacktestResult)
        assert len(result.returns) == len(sample_data)
        assert len(result.positions) == len(sample_data)
        assert len(result.portfolio_values) == len(sample_data)
        assert len(result.metrics) > 0
        assert len(result.trades) >= 0
        assert len(result.daily_returns) > 0
        assert len(result.timestamps) == len(sample_data)
    
    def test_position_limits(self, backtester, sample_data):
        """Test position limits enforcement."""
        # Create model that tries to exceed limits
        class AggressiveModel:
            def get_action(self, market_features, event_features):
                return torch.tensor(10), torch.tensor(10)  # Maximum actions
        
        model = AggressiveModel()
        result = backtester.run_backtest(sample_data, model)
        
        # Check position limits
        assert all(abs(pos) <= backtester.max_position for pos in result.positions)
    
    def test_daily_flattening(self, backtester, sample_data):
        """Test daily position flattening."""
        # Create model that takes positions
        class PositionModel:
            def get_action(self, market_features, event_features):
                return torch.tensor(10), torch.tensor(5)
        
        model = PositionModel()
        result = backtester.run_backtest(sample_data, model)
        
        # Check that positions are managed
        assert len(result.positions) == len(sample_data)
        assert all(isinstance(pos, (int, float)) for pos in result.positions)


class TestBacktestResult:
    """Test cases for BacktestResult."""
    
    def test_backtest_result_creation(self):
        """Test BacktestResult creation."""
        returns = np.random.randn(100)
        positions = np.random.randn(100)
        portfolio_values = np.cumsum(returns) + 1000000
        metrics = {'sharpe_ratio': 1.5, 'total_return': 0.1}
        trades = [{'quantity': 10, 'price': 100}]
        daily_returns = np.random.randn(10)
        timestamps = pd.date_range('2023-01-01', periods=100, freq='1min')
        
        result = BacktestResult(
            returns=returns,
            positions=positions,
            portfolio_values=portfolio_values,
            metrics=metrics,
            trades=trades,
            daily_returns=daily_returns,
            timestamps=timestamps
        )
        
        assert len(result.returns) == 100
        assert len(result.positions) == 100
        assert len(result.portfolio_values) == 100
        assert len(result.metrics) == 2
        assert len(result.trades) == 1
        assert len(result.daily_returns) == 10
        assert len(result.timestamps) == 100


class TestBacktestComparison:
    """Test cases for backtest comparison functions."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample market data."""
        dates = pd.date_range('2023-01-01 09:30', periods=100, freq='1min')
        return pd.DataFrame({
            'timestamp': dates,
            'open': np.random.randn(100).cumsum() + 100,
            'high': np.random.randn(100).cumsum() + 102,
            'low': np.random.randn(100).cumsum() + 98,
            'close': np.random.randn(100).cumsum() + 100,
            'volume': np.random.randint(1000, 10000, 100),
            'zclose': np.random.randn(100) * 0.01,
            'ma_5': np.random.randn(100) * 0.01
        })
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'trading': {
                'max_position': 50,
                'leverage': 5.0,
                'initial_cash': 1000000,
                'episode_length': 100,
                'flatten_at_close': True,
                'price_buckets': 21,
                'quantity_buckets': 11,
                'commission_rate': 3e-6,
                'slippage_rate': 0.0
            }
        }
    
    def test_run_backtest_comparison(self, sample_data, config):
        """Test running backtest comparison."""
        # Create dummy models
        class Model1:
            def get_action(self, market_features, event_features):
                return torch.tensor(10), torch.tensor(5)
        
        class Model2:
            def get_action(self, market_features, event_features):
                return torch.tensor(10), torch.tensor(3)
        
        models = {
            'Model1': Model1(),
            'Model2': Model2()
        }
        
        results = run_backtest_comparison(sample_data, models, config)
        
        assert len(results) == 2
        assert 'Model1' in results
        assert 'Model2' in results
        assert all(isinstance(result, BacktestResult) for result in results.values())
    
    def test_create_backtest_report(self, sample_data, config):
        """Test creating backtest report."""
        # Create dummy results
        result1 = BacktestResult(
            returns=np.random.randn(100),
            positions=np.random.randn(100),
            portfolio_values=np.cumsum(np.random.randn(100)) + 1000000,
            metrics={'sharpe_ratio': 1.5, 'total_return': 0.1, 'max_drawdown': -0.05, 
                     'sortino_ratio': 1.6, 'calmar_ratio': 2.0, 'volatility': 0.1, 
                     'hit_rate': 0.5, 'turnover': 1.0},
            trades=[],
            daily_returns=np.random.randn(10),
            timestamps=pd.date_range('2023-01-01', periods=100, freq='1min')
        )
        
        result2 = BacktestResult(
            returns=np.random.randn(100),
            positions=np.random.randn(100),
            portfolio_values=np.cumsum(np.random.randn(100)) + 1000000,
            metrics={'sharpe_ratio': 1.2, 'total_return': 0.08, 'max_drawdown': -0.03,
                     'sortino_ratio': 1.4, 'calmar_ratio': 2.5, 'volatility': 0.1,
                     'hit_rate': 0.4, 'turnover': 0.8},
            trades=[],
            daily_returns=np.random.randn(10),
            timestamps=pd.date_range('2023-01-01', periods=100, freq='1min')
        )
        
        results = {
            'Model1': result1,
            'Model2': result2
        }
        
        report = create_backtest_report(results)
        
        assert isinstance(report, pd.DataFrame)
        assert len(report) == 2
        assert 'Model' in report.columns
        assert 'Sharpe Ratio' in report.columns
        assert 'Total Return' in report.columns
        assert 'Max Drawdown' in report.columns


if __name__ == "__main__":
    pytest.main([__file__])
