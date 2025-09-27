"""
Tests for trading environment.
"""

import pytest
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta

from src.env import FuturesTradingEnv, create_trading_env
from src.costs import CostModel


class TestFuturesTradingEnv:
    """Test cases for FuturesTradingEnv."""
    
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
    
    def test_env_initialization(self, sample_data, config):
        """Test environment initialization."""
        env = FuturesTradingEnv(sample_data, config)
        
        assert env.max_position == 50
        assert env.leverage == 5.0
        assert env.initial_cash == 1000000
        assert env.episode_length == 100
        
        # Check action space
        assert env.action_space.nvec[0] == 21  # Price buckets
        assert env.action_space.nvec[1] == 11  # Quantity buckets
        
        # Check observation space
        assert env.observation_space.shape[0] > 0
    
    def test_env_reset(self, sample_data, config):
        """Test environment reset."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        assert obs is not None
        assert len(obs) == env.observation_space.shape[0]
        assert env.current_step == 0
        assert env.state is not None
        assert env.state.position == 0.0
        assert env.state.cash == env.initial_cash
    
    def test_env_step(self, sample_data, config):
        """Test environment step."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Take a random action
        action = env.action_space.sample()
        next_obs, reward, done, truncated, info = env.step(action)
        
        assert next_obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_position_bounds(self, sample_data, config):
        """Test position bounds enforcement."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Try to exceed position limits
        for _ in range(10):
            action = np.array([10, 10])  # Maximum buy action
            obs, reward, done, truncated, info = env.step(action)
            
            # Position should not exceed max_position
            assert abs(env.state.position) <= env.max_position
    
    def test_daily_flattening(self, sample_data, config):
        """Test daily position flattening."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Take some positions
        for _ in range(5):
            action = np.array([10, 5])  # Buy action
            obs, reward, done, truncated, info = env.step(action)
        
        # Simulate end of day
        env.current_step = env.episode_length - 1
        env._is_end_of_day = lambda x: True
        
        # Position should be flattened
        assert env.state.position == 0.0
    
    def test_reward_calculation(self, sample_data, config):
        """Test reward calculation."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Take action and check reward
        action = np.array([10, 5])
        obs, reward, done, truncated, info = env.step(action)
        
        assert isinstance(reward, (int, float))
        # Reward should be based on price change and position
        assert reward == 0.0  # First step has no reward
    
    def test_episode_completion(self, sample_data, config):
        """Test episode completion."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Run until episode ends
        step_count = 0
        while step_count < env.episode_length:
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            step_count += 1
            
            if done:
                break
        
        assert done or step_count >= env.episode_length
    
    def test_info_dict(self, sample_data, config):
        """Test info dictionary contents."""
        env = FuturesTradingEnv(sample_data, config)
        obs, info = env.reset()
        
        # Take action and check info
        action = np.array([10, 5])
        obs, reward, done, truncated, info = env.step(action)
        
        expected_keys = ['timestamp', 'price', 'position', 'cash', 'time_remaining']
        for key in expected_keys:
            assert key in info
    
    def test_create_trading_env(self, sample_data, config):
        """Test trading environment factory function."""
        env = create_trading_env(sample_data, config)
        
        assert isinstance(env, FuturesTradingEnv)
        assert env.max_position == 50
        assert env.leverage == 5.0


class TestCostModel:
    """Test cases for CostModel."""
    
    @pytest.fixture
    def cost_model(self):
        """Create cost model."""
        trading_config = {
            'commission_rate': 3e-6,
            'slippage_rate': 0.0
        }
        return CostModel(trading_config)
    
    def test_cost_calculation(self, cost_model):
        """Test cost calculation."""
        # Test buy order
        cost = cost_model.calculate_cost(10.0, 100.0, 0.0)
        assert cost > 0
        assert cost == 10.0 * 100.0 * 3e-6  # Commission only
        
        # Test sell order
        cost = cost_model.calculate_cost(-10.0, 100.0, 0.0)
        assert cost > 0
        assert cost == 10.0 * 100.0 * 3e-6  # Commission only
        
        # Test no trade
        cost = cost_model.calculate_cost(0.0, 100.0, 0.0)
        assert cost == 0.0
    
    def test_cost_with_slippage(self):
        """Test cost calculation with slippage."""
        trading_config = {
            'commission_rate': 3e-6,
            'slippage_rate': 0.001
        }
        cost_model = CostModel(trading_config)
        
        cost = cost_model.calculate_cost(10.0, 100.0, 0.0)
        expected_cost = 10.0 * 100.0 * (3e-6 + 0.001)
        assert abs(cost - expected_cost) < 1e-6
    
    def test_cost_with_previous_position(self, cost_model):
        """Test cost calculation with previous position."""
        # Test position change
        cost = cost_model.calculate_cost(5.0, 100.0, 10.0)
        assert cost > 0
        
        # Test no position change
        cost = cost_model.calculate_cost(0.0, 100.0, 10.0)
        assert cost == 0.0


if __name__ == "__main__":
    pytest.main([__file__])
