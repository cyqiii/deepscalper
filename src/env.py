"""
Trading environment for DeepScalper Treasury futures trading.

Implements a Gymnasium-style environment for intraday futures trading with
event features, position management, and reward calculation as per the paper.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from gymnasium import spaces
from dataclasses import dataclass

from .features import create_private_state
from .costs import CostModel

logger = logging.getLogger(__name__)


@dataclass
class TradingState:
    """Represents the current state of the trading environment."""
    timestamp: pd.Timestamp
    price: float
    position: float
    cash: float
    time_remaining: float
    market_features: np.ndarray
    private_state: np.ndarray
    episode_step: int
    episode_return: float
    episode_volume: float


class FuturesTradingEnv(gym.Env):
    """
    Gymnasium-style environment for Treasury futures trading.
    
    Each episode represents one trading day with minute-by-minute decisions.
    The agent can place limit orders with specific price and quantity targets.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}
    
    def __init__(self, 
                 data: pd.DataFrame,
                 config: Dict,
                 cost_model: Optional[CostModel] = None,
                 render_mode: Optional[str] = None):
        """
        Initialize the trading environment.
        
        Args:
            data: DataFrame with OHLCV and event features
            config: Configuration dictionary
            cost_model: Cost model for commissions and slippage
            render_mode: Rendering mode for visualization
        """
        super().__init__()
        
        self.data = data.reset_index(drop=True)
        self.config = config
        self.cost_model = cost_model or CostModel(config['trading'])
        self.render_mode = render_mode
        
        # Trading parameters
        self.trading_config = config['trading']
        self.max_position = self.trading_config['max_position']
        self.leverage = self.trading_config['leverage']
        self.initial_cash = self.trading_config['initial_cash']
        self.episode_length = self.trading_config['episode_length']
        self.flatten_at_close = self.trading_config['flatten_at_close']
        
        # Action space configuration
        self.price_buckets = self.trading_config['price_buckets']
        self.quantity_buckets = self.trading_config['quantity_buckets']
        
        # Create action and observation spaces
        self._create_spaces()
        
        # Episode state
        self.current_step = 0
        self.current_episode = 0
        self.state = None
        self.episode_data = None
        self.episode_returns = []
        self.episode_actions = []
        
        # Feature columns (exclude metadata)
        self.feature_cols = self._get_feature_columns()
        
        logger.info(f"Initialized trading environment with {len(self.data)} data points")
    
    def _create_spaces(self):
        """Create action and observation spaces."""
        # Action space: two discrete actions (price, quantity)
        self.action_space = spaces.MultiDiscrete([
            self.price_buckets,  # Price action
            self.quantity_buckets  # Quantity action
        ])
        
        # Observation space: market features + private state
        n_features = len(self._get_feature_columns())
        n_private = 3  # position, cash, time_remaining
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_features + n_private,),
            dtype=np.float32
        )
    
    def _get_feature_columns(self) -> List[str]:
        """Get feature column names (exclude metadata)."""
        exclude_cols = ['timestamp', 'symbol', 'source_file']
        return [col for col in self.data.columns if col not in exclude_cols]
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to start a new episode.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options for reset
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        # Select random episode (trading day)
        available_episodes = self._get_available_episodes()
        if not available_episodes:
            raise ValueError("No available episodes in data")
        
        self.current_episode = self.np_random.choice(available_episodes)
        self.episode_data = self._get_episode_data(self.current_episode)
        
        # Reset episode state
        self.current_step = 0
        self.state = self._create_initial_state()
        self.episode_returns = []
        self.episode_actions = []
        
        # Create initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        logger.debug(f"Reset environment: episode {self.current_episode}, step {self.current_step}")
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Array of [price_action, quantity_action]
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.state is None:
            raise ValueError("Environment not reset. Call reset() first.")
        
        # Parse action
        price_action, quantity_action = action
        price_target, quantity_target = self._decode_action(price_action, quantity_action)
        
        # Execute trade
        trade_result = self._execute_trade(price_target, quantity_target)
        
        # Update state
        self._update_state(trade_result)
        
        # Calculate reward
        reward = self._calculate_reward(trade_result)
        
        # Check if episode is done
        done = self._is_done()
        
        # Get next observation
        if not done:
            observation = self._get_observation()
        else:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        
        info = self._get_info()
        info.update(trade_result)
        
        return observation, reward, done, False, info
    
    def _get_available_episodes(self) -> List[int]:
        """Get list of available trading days (episodes)."""
        if 'timestamp' not in self.data.columns:
            return [0]  # Single episode if no timestamp
        
        # Group by date to find trading days
        self.data['date'] = pd.to_datetime(self.data['timestamp']).dt.date
        daily_counts = self.data.groupby('date').size()
        
        # Filter days with sufficient data
        min_steps = self.episode_length // 2  # At least half day of data
        valid_days = daily_counts[daily_counts >= min_steps].index
        
        return list(range(len(valid_days)))
    
    def _get_episode_data(self, episode_idx: int) -> pd.DataFrame:
        """Get data for a specific episode."""
        if 'timestamp' not in self.data.columns:
            return self.data
        
        # Get data for the episode date
        self.data['date'] = pd.to_datetime(self.data['timestamp']).dt.date
        unique_dates = sorted(self.data['date'].unique())
        
        if episode_idx >= len(unique_dates):
            episode_idx = episode_idx % len(unique_dates)
        
        episode_date = unique_dates[episode_idx]
        episode_data = self.data[self.data['date'] == episode_date].copy()
        
        return episode_data.reset_index(drop=True)
    
    def _create_initial_state(self) -> TradingState:
        """Create initial state for the episode."""
        if len(self.episode_data) == 0:
            raise ValueError("No data available for episode")
        
        # Get initial market data
        initial_row = self.episode_data.iloc[0]
        timestamp = pd.to_datetime(initial_row['timestamp'])
        price = float(initial_row['close'])
        
        # Initial position and cash
        position = 0.0
        cash = self.initial_cash
        time_remaining = 1.0  # Full day remaining
        
        # Market features
        market_features = initial_row[self.feature_cols].values.astype(np.float32)
        
        # Private state
        private_state = create_private_state(position, cash, time_remaining)
        
        return TradingState(
            timestamp=timestamp,
            price=price,
            position=position,
            cash=cash,
            time_remaining=time_remaining,
            market_features=market_features,
            private_state=private_state,
            episode_step=0,
            episode_return=0.0,
            episode_volume=0.0
        )
    
    def _decode_action(self, price_action: int, quantity_action: int) -> Tuple[float, float]:
        """
        Decode discrete actions to price and quantity targets.
        
        Args:
            price_action: Discrete price action (0 to price_buckets-1)
            quantity_action: Discrete quantity action (0 to quantity_buckets-1)
            
        Returns:
            Tuple of (price_target, quantity_target)
        """
        # Price target: relative to current price
        price_center = self.price_buckets // 2
        price_offset = (price_action - price_center) / price_center * 0.01  # ±1% range
        price_target = self.state.price * (1 + price_offset)
        
        # Quantity target: relative to max position
        if quantity_action == 0:
            quantity_target = 0.0  # No trade
        else:
            quantity_ratio = (quantity_action - 1) / (self.quantity_buckets - 2)  # 0 to 1
            quantity_target = quantity_ratio * self.max_position
        
        return price_target, quantity_target
    
    def _execute_trade(self, price_target: float, quantity_target: float) -> Dict[str, Any]:
        """
        Execute a trade and return results.
        
        Args:
            price_target: Target price for the trade
            quantity_target: Target quantity for the trade
            
        Returns:
            Dictionary with trade execution results
        """
        # Get current market data
        if self.current_step >= len(self.episode_data):
            return {'executed': False, 'quantity': 0, 'price': self.state.price, 'cost': 0}
        
        current_row = self.episode_data.iloc[self.current_step]
        current_price = float(current_row['close'])
        
        # Simple execution logic: market order if limit price is favorable
        executed = False
        executed_quantity = 0.0
        executed_price = current_price
        
        if quantity_target > 0:  # Buy order
            if price_target >= current_price:  # Marketable limit order
                executed = True
                executed_quantity = min(quantity_target, self.max_position - self.state.position)
                executed_price = current_price
        elif quantity_target < 0:  # Sell order
            if price_target <= current_price:  # Marketable limit order
                executed = True
                executed_quantity = max(quantity_target, -self.max_position - self.state.position)
                executed_price = current_price
        
        # Calculate costs
        cost = 0.0
        if executed and executed_quantity != 0:
            cost = self.cost_model.calculate_cost(
                executed_quantity, executed_price, self.state.position
            )
        
        return {
            'executed': executed,
            'quantity': executed_quantity,
            'price': executed_price,
            'cost': cost,
            'target_price': price_target,
            'target_quantity': quantity_target
        }
    
    def _update_state(self, trade_result: Dict[str, Any]):
        """Update the current state based on trade execution."""
        if trade_result['executed']:
            # Update position and cash
            self.state.position += trade_result['quantity']
            self.state.cash -= trade_result['quantity'] * trade_result['price'] + trade_result['cost']
            
            # Update episode volume
            self.state.episode_volume += abs(trade_result['quantity'])
        
        # Update time remaining
        self.state.time_remaining = 1.0 - (self.current_step + 1) / len(self.episode_data)
        
        # Update episode step
        self.current_step += 1
        
        # Update market features if not at end
        if self.current_step < len(self.episode_data):
            current_row = self.episode_data.iloc[self.current_step]
            self.state.timestamp = pd.to_datetime(current_row['timestamp'])
            self.state.price = float(current_row['close'])
            self.state.market_features = current_row[self.feature_cols].values.astype(np.float32)
        
        # Update private state
        self.state.private_state = create_private_state(
            self.state.position, self.state.cash, self.state.time_remaining
        )
        
        # Daily flattening at the end of episode
        if self.flatten_at_close and self._is_done():
            if self.state.position != 0:
                # Flatten position at current price
                flatten_cost = self.cost_model.calculate_cost(
                    -self.state.position, self.state.price, self.state.position
                )
                self.state.cash -= self.state.position * self.state.price + flatten_cost
                self.state.position = 0.0
                # Re-update private state after flattening
                self.state.private_state = create_private_state(
                    self.state.position, self.state.cash, self.state.time_remaining
                )
    
    def _calculate_reward(self, trade_result: Dict[str, Any]) -> float:
        """
        Calculate reward for the current step.
        
        Implements the base P&L reward from the paper:
        r_t = (p_{t+1}^c - p_t^c) * pos_t - δ * p_t^c * |pos_t - pos_{t-1}|
        """
        if self.current_step == 0:
            return 0.0  # No reward on first step
        
        # Get previous and current prices
        prev_price = float(self.episode_data.iloc[self.current_step - 1]['close'])
        current_price = self.state.price
        
        # Calculate price change return (handle division by zero)
        if prev_price == 0 or np.isnan(prev_price) or np.isinf(prev_price):
            price_return = 0.0  # No return if previous price is invalid
        else:
            price_return = (current_price - prev_price) / prev_price
        
        # Base P&L reward
        position_value = self.state.position * current_price
        base_reward = price_return * position_value
        
        # Transaction cost penalty
        if trade_result['executed']:
            cost_penalty = trade_result['cost']
        else:
            cost_penalty = 0.0
        
        reward = base_reward - cost_penalty
        
        # Store for episode tracking
        self.episode_returns.append(reward)
        
        return reward
    
    def _is_done(self) -> bool:
        """Check if the episode is done."""
        # Episode ends when we reach the end of data or trading day
        return self.current_step >= len(self.episode_data)
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation vector."""
        if self.state is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        
        # Combine market features and private state
        observation = np.concatenate([
            self.state.market_features,
            self.state.private_state
        ])
        
        return observation.astype(np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get current info dictionary."""
        if self.state is None:
            return {}
        
        return {
            'timestamp': self.state.timestamp,
            'price': self.state.price,
            'position': self.state.position,
            'cash': self.state.cash,
            'time_remaining': self.state.time_remaining,
            'episode_step': self.current_step,
            'episode_return': sum(self.episode_returns),
            'episode_volume': self.state.episode_volume
        }
    
    def render(self):
        """Render the current state of the environment."""
        if self.render_mode == "human":
            if self.state is not None:
                print(f"Step: {self.current_step}")
                print(f"Price: ${self.state.price:.2f}")
                print(f"Position: {self.state.position:.2f}")
                print(f"Cash: ${self.state.cash:.2f}")
                print(f"Time Remaining: {self.state.time_remaining:.2f}")
                print(f"Episode Return: ${sum(self.episode_returns):.2f}")
                print("-" * 40)
    
    def close(self):
        """Clean up environment resources."""
        pass


def create_trading_env(data: pd.DataFrame, config: Dict, **kwargs) -> FuturesTradingEnv:
    """
    Factory function to create a trading environment.
    
    Args:
        data: DataFrame with market and event data
        config: Configuration dictionary
        **kwargs: Additional arguments for environment
        
    Returns:
        Configured trading environment
    """
    return FuturesTradingEnv(data, config, **kwargs)


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create sample data
    sample_data = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01 09:30', periods=390, freq='1min'),
        'open': np.random.randn(390).cumsum() + 100,
        'high': np.random.randn(390).cumsum() + 102,
        'low': np.random.randn(390).cumsum() + 98,
        'close': np.random.randn(390).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 390)
    })
    
    # Add some technical indicators
    sample_data['zclose'] = sample_data['close'].pct_change()
    sample_data['ma_5'] = sample_data['close'].rolling(5).mean()
    
    # Create environment
    env = create_trading_env(sample_data, config)
    
    # Test environment
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Run a few steps
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"Step {step}: reward={reward:.4f}, done={done}")
        if done:
            break
    
    env.close()
