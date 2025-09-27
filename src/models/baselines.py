"""
Baseline models for DeepScalper comparison.

Implements traditional, ML, and RL baselines as described in the paper:
- Traditional: Mean Reversion (MV), Time Series Momentum (TSM), Buy & Hold (BAH)
- ML: MLP, GRU, LightGBM price prediction
- RL: DQN, DeepScalper variants (no hindsight, no auxiliary)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

logger = logging.getLogger(__name__)


class TraditionalBaseline:
    """Base class for traditional trading strategies."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.trading_config = config['trading']
        self.max_position = self.trading_config['max_position']
        self.leverage = self.trading_config['leverage']
        
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict trading signals."""
        raise NotImplementedError
    
    def get_positions(self, data: pd.DataFrame) -> np.ndarray:
        """Get position sizes based on predictions."""
        signals = self.predict(data)
        positions = np.clip(signals * self.max_position, -self.max_position, self.max_position)
        return positions


class MeanReversion(TraditionalBaseline):
    """Mean Reversion strategy."""
    
    def __init__(self, config: Dict, lookback_period: int = 20, threshold: float = 0.02):
        super().__init__(config)
        self.lookback_period = lookback_period
        self.threshold = threshold
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict mean reversion signals."""
        close_prices = data['close'].values
        signals = np.zeros(len(close_prices))
        
        for i in range(self.lookback_period, len(close_prices)):
            # Calculate mean and standard deviation
            window = close_prices[i-self.lookback_period:i]
            mean_price = np.mean(window)
            std_price = np.std(window)
            
            # Current price deviation from mean
            deviation = (close_prices[i] - mean_price) / std_price
            
            # Mean reversion signal
            if deviation > self.threshold:
                signals[i] = -1  # Sell (price too high)
            elif deviation < -self.threshold:
                signals[i] = 1   # Buy (price too low)
            else:
                signals[i] = 0   # Hold
        
        return signals


class TimeSeriesMomentum(TraditionalBaseline):
    """Time Series Momentum strategy."""
    
    def __init__(self, config: Dict, lookback_period: int = 20, threshold: float = 0.02):
        super().__init__(config)
        self.lookback_period = lookback_period
        self.threshold = threshold
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict momentum signals."""
        close_prices = data['close'].values
        signals = np.zeros(len(close_prices))
        
        for i in range(self.lookback_period, len(close_prices)):
            # Calculate momentum
            momentum = (close_prices[i] - close_prices[i-self.lookback_period]) / close_prices[i-self.lookback_period]
            
            # Momentum signal
            if momentum > self.threshold:
                signals[i] = 1   # Buy (upward momentum)
            elif momentum < -self.threshold:
                signals[i] = -1  # Sell (downward momentum)
            else:
                signals[i] = 0   # Hold
        
        return signals


class BuyAndHold(TraditionalBaseline):
    """Buy and Hold strategy."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.position = 1.0  # Always long
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict buy and hold signals."""
        return np.ones(len(data))


class MLBaseline:
    """Base class for ML-based baselines."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.trading_config = config['trading']
        self.max_position = self.trading_config['max_position']
        self.model = None
        self.feature_columns = None
        
    def prepare_features(self, data: pd.DataFrame) -> np.ndarray:
        """Prepare features for ML model."""
        # Use technical indicators as features
        features = []
        
        # Price features
        features.append(data['close'].pct_change().fillna(0))
        features.append(data['close'].rolling(5).mean().pct_change().fillna(0))
        features.append(data['close'].rolling(10).mean().pct_change().fillna(0))
        features.append(data['close'].rolling(20).mean().pct_change().fillna(0))
        
        # Volume features
        features.append(data['volume'].pct_change().fillna(0))
        features.append(data['volume'].rolling(5).mean().pct_change().fillna(0))
        
        # Volatility features
        features.append(data['close'].rolling(5).std().fillna(0))
        features.append(data['close'].rolling(10).std().fillna(0))
        
        # Combine features
        feature_matrix = np.column_stack(features)
        return feature_matrix
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict using ML model."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        features = self.prepare_features(data)
        predictions = self.model.predict(features)
        
        # Convert predictions to trading signals
        signals = np.zeros(len(predictions))
        signals[predictions > 0.01] = 1   # Buy
        signals[predictions < -0.01] = -1  # Sell
        
        return signals
    
    def get_positions(self, data: pd.DataFrame) -> np.ndarray:
        """Get position sizes based on predictions."""
        signals = self.predict(data)
        positions = np.clip(signals * self.max_position, -self.max_position, self.max_position)
        return positions


class MLPBaseline(MLBaseline):
    """MLP baseline for price prediction."""
    
    def __init__(self, config: Dict, hidden_dims: List[int] = [64, 32], learning_rate: float = 1e-3, num_epochs: int = 100):
        super().__init__(config)
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.model = None
    
    def train(self, data: pd.DataFrame):
        """Train MLP model."""
        features = self.prepare_features(data)
        
        # Create targets (next period returns)
        targets = data['close'].pct_change().shift(-1).fillna(0).values
        
        # Remove NaN values
        valid_idx = ~(np.isnan(features).any(axis=1) | np.isnan(targets))
        features = features[valid_idx]
        targets = targets[valid_idx]
        
        # Build MLP model
        input_dim = features.shape[1]
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)
        
        # Train model
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        for epoch in range(self.num_epochs):
            optimizer.zero_grad()
            predictions = self.model(torch.FloatTensor(features)).squeeze()
            loss = criterion(predictions, torch.FloatTensor(targets))
            loss.backward()
            optimizer.step()
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict using trained MLP."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        features = self.prepare_features(data)
        with torch.no_grad():
            predictions = self.model(torch.FloatTensor(features)).squeeze().numpy()
        
        # Convert predictions to trading signals
        signals = np.zeros(len(predictions))
        signals[predictions > 0.01] = 1   # Buy
        signals[predictions < -0.01] = -1  # Sell
        
        return signals


class GRUBaseline(MLBaseline):
    """GRU baseline for price prediction."""
    
    def __init__(self, config: Dict, hidden_dim: int = 64, num_layers: int = 2, learning_rate: float = 1e-3, num_epochs: int = 100):
        super().__init__(config)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.model = None
        self.sequence_length = 20
    
    def prepare_sequences(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for GRU."""
        features = self.prepare_features(data)
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(self.sequence_length, len(features)):
            sequences.append(features[i-self.sequence_length:i])
            targets.append(data['close'].pct_change().iloc[i])
        
        return np.array(sequences), np.array(targets)
    
    def train(self, data: pd.DataFrame):
        """Train GRU model."""
        sequences, targets = self.prepare_sequences(data)
        
        # Remove NaN values
        valid_idx = ~(np.isnan(sequences).any(axis=(1, 2)) | np.isnan(targets))
        sequences = sequences[valid_idx]
        targets = targets[valid_idx]
        
        # Build GRU model
        input_dim = sequences.shape[2]
        self.model = nn.GRU(
            input_size=input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True
        )
        
        self.output_layer = nn.Linear(self.hidden_dim, 1)
        
        # Train model
        optimizer = torch.optim.Adam(list(self.model.parameters()) + list(self.output_layer.parameters()), 
                                   lr=self.learning_rate)
        criterion = nn.MSELoss()
        
        for epoch in range(self.num_epochs):
            optimizer.zero_grad()
            gru_out, _ = self.model(torch.FloatTensor(sequences))
            predictions = self.output_layer(gru_out[:, -1, :]).squeeze()
            loss = criterion(predictions, torch.FloatTensor(targets))
            loss.backward()
            optimizer.step()
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict using trained GRU."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        sequences, _ = self.prepare_sequences(data)
        with torch.no_grad():
            gru_out, _ = self.model(torch.FloatTensor(sequences))
            predictions = self.output_layer(gru_out[:, -1, :]).squeeze().numpy()
        
        # Convert predictions to trading signals
        signals = np.zeros(len(predictions))
        signals[predictions > 0.01] = 1   # Buy
        signals[predictions < -0.01] = -1  # Sell
        
        return signals


class LightGBMBaseline(MLBaseline):
    """LightGBM baseline for price prediction."""
    
    def __init__(self, config: Dict, num_leaves: int = 31, learning_rate: float = 0.1, num_boost_round: int = 100):
        super().__init__(config)
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.num_boost_round = num_boost_round
    
    def train(self, data: pd.DataFrame):
        """Train LightGBM model."""
        features = self.prepare_features(data)
        
        # Create targets (next period returns)
        targets = data['close'].pct_change().shift(-1).fillna(0).values
        
        # Remove NaN values
        valid_idx = ~(np.isnan(features).any(axis=1) | np.isnan(targets))
        features = features[valid_idx]
        targets = targets[valid_idx]
        
        # Train LightGBM model
        train_data = lgb.Dataset(features, label=targets)
        
        params = {
            'objective': 'regression',
            'metric': 'mse',
            'num_leaves': self.num_leaves,
            'learning_rate': self.learning_rate,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.num_boost_round,
            valid_sets=[train_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
        )
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Predict using trained LightGBM."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        features = self.prepare_features(data)
        predictions = self.model.predict(features)
        
        # Convert predictions to trading signals
        signals = np.zeros(len(predictions))
        signals[predictions > 0.01] = 1   # Buy
        signals[predictions < -0.01] = -1  # Sell
        
        return signals


class DQNBaseline(nn.Module):
    """DQN baseline for comparison with DeepScalper."""
    
    def __init__(self, config: Dict, input_dim: int, action_dim: int):
        super().__init__()
        self.config = config
        self.input_dim = input_dim
        self.action_dim = action_dim
        
        # Simple DQN network
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, action_dim)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through DQN."""
        return self.network(x)
    
    def get_action(self, x: torch.Tensor, epsilon: float = 0.0) -> torch.Tensor:
        """Get action from DQN."""
        with torch.no_grad():
            q_values = self.forward(x)
            if epsilon > 0 and self.training:
                if torch.rand(1).item() < epsilon:
                    return torch.randint(0, self.action_dim, (x.shape[0],))
                else:
                    return q_values.argmax(dim=1)
            else:
                return q_values.argmax(dim=1)


def create_baseline_model(config: Dict, 
                         model_type: str,
                         input_dim: int = None,
                         action_dim: int = None) -> Any:
    """
    Factory function to create baseline models.
    
    Args:
        config: Configuration dictionary
        model_type: Type of baseline model
        input_dim: Input dimension (for neural networks)
        action_dim: Action dimension (for neural networks)
        
    Returns:
        Configured baseline model
    """
    if model_type == "mean_reversion":
        return MeanReversion(config)
    elif model_type == "time_series_momentum":
        return TimeSeriesMomentum(config)
    elif model_type == "buy_and_hold":
        return BuyAndHold(config)
    elif model_type == "mlp":
        return MLPBaseline(config)
    elif model_type == "gru":
        return GRUBaseline(config)
    elif model_type == "lightgbm":
        return LightGBMBaseline(config)
    elif model_type == "dqn":
        if input_dim is None or action_dim is None:
            raise ValueError("input_dim and action_dim required for DQN")
        return DQNBaseline(config, input_dim, action_dim)
    else:
        raise ValueError(f"Unknown baseline model type: {model_type}")


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Test traditional baselines
    mv_model = create_baseline_model(config, "mean_reversion")
    tsm_model = create_baseline_model(config, "time_series_momentum")
    bah_model = create_baseline_model(config, "buy_and_hold")
    
    # Test ML baselines
    mlp_model = create_baseline_model(config, "mlp")
    gru_model = create_baseline_model(config, "gru")
    lgb_model = create_baseline_model(config, "lightgbm")
    
    # Test RL baseline
    dqn_model = create_baseline_model(config, "dqn", input_dim=128, action_dim=21)
    
    print("All baseline models created successfully!")
    print(f"Traditional: {len([mv_model, tsm_model, bah_model])} models")
    print(f"ML: {len([mlp_model, gru_model, lgb_model])} models")
    print(f"RL: {len([dqn_model])} models")
