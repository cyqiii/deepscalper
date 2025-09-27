"""
Feature engineering for DeepScalper Treasury futures trading.

This module implements the technical indicators and feature preprocessing
as described in the DeepScalper paper, adapted for Treasury futures with event features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Implements the 11 technical indicators from the DeepScalper paper."""
    
    @staticmethod
    def zopen(open_prices: pd.Series, close_prices: pd.Series) -> pd.Series:
        """Normalized open price: (open_t / close_{t-1}) - 1"""
        return (open_prices / close_prices.shift(1)) - 1
    
    @staticmethod
    def zhigh(high_prices: pd.Series, close_prices: pd.Series) -> pd.Series:
        """Normalized high price: (high_t / close_{t-1}) - 1"""
        return (high_prices / close_prices.shift(1)) - 1
    
    @staticmethod
    def zlow(low_prices: pd.Series, close_prices: pd.Series) -> pd.Series:
        """Normalized low price: (low_t / close_{t-1}) - 1"""
        return (low_prices / close_prices.shift(1)) - 1
    
    @staticmethod
    def zclose(close_prices: pd.Series) -> pd.Series:
        """Normalized close price: (close_t / close_{t-1}) - 1"""
        return (close_prices / close_prices.shift(1)) - 1
    
    @staticmethod
    def zadj_close(adj_close_prices: pd.Series) -> pd.Series:
        """Normalized adjusted close price: (adj_close_t / adj_close_{t-1}) - 1"""
        return (adj_close_prices / adj_close_prices.shift(1)) - 1
    
    @staticmethod
    def moving_average_ratio(prices: pd.Series, window: int) -> pd.Series:
        """Moving average ratio: close_t / MA(close, window) - 1"""
        ma = prices.rolling(window=window).mean()
        return (prices / ma) - 1
    
    @classmethod
    def compute_all_indicators(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all 11 technical indicators as specified in the paper.
        
        Args:
            df: DataFrame with OHLCV columns
            
        Returns:
            DataFrame with additional indicator columns
        """
        df = df.copy()
        
        # Basic normalized prices (4 indicators)
        df['zopen'] = cls.zopen(df['open'], df['close'])
        df['zhigh'] = cls.zhigh(df['high'], df['close'])
        df['zlow'] = cls.zlow(df['low'], df['close'])
        df['zclose'] = cls.zclose(df['close'])
        
        # Adjusted close if available, otherwise use close
        if 'adj_close' in df.columns:
            df['zadj_close'] = cls.zadj_close(df['adj_close'])
        else:
            df['zadj_close'] = df['zclose']  # Use zclose as fallback
        
        # Moving average ratios (6 indicators)
        ma_windows = [5, 10, 15, 20, 25, 30]
        for window in ma_windows:
            df[f'zd_{window}'] = cls.moving_average_ratio(df['close'], window)
        
        # Handle NaN values
        df = df.bfill().fillna(0)
        
        logger.info(f"Computed {len(ma_windows) + 5} technical indicators")
        return df


class EventFeatureEngineer:
    """Engineers features from economic event data."""
    
    def __init__(self, event_types: List[str]):
        self.event_types = event_types
    
    def engineer_event_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features from event data.
        
        Args:
            df: DataFrame with event features
            
        Returns:
            DataFrame with additional engineered features
        """
        df = df.copy()
        
        # Event intensity features
        df['event_intensity'] = df['total_past_events'] + df['total_future_events']
        
        # Event recency features (inverse of hours ago)
        for event_type in self.event_types:
            past_hours_col = f'past_{event_type}_hours_ago'
            if past_hours_col in df.columns:
                # Convert to recency score (higher = more recent)
                df[f'{event_type}_recency'] = 1 / (1 + df[past_hours_col])
        
        # Event anticipation features
        for event_type in self.event_types:
            future_hours_col = f'future_{event_type}_hours_ahead'
            if future_hours_col in df.columns:
                # Convert to anticipation score (higher = closer event)
                df[f'{event_type}_anticipation'] = 1 / (1 + df[future_hours_col])
        
        # Event clustering features
        df['event_clustering'] = df['total_past_events'] * df['total_future_events']
        
        # Market event proximity (FOMC meetings are most important)
        if 'fomc_meeting' in self.event_types:
            fomc_cols = [col for col in df.columns if 'fomc_meeting' in col]
            if fomc_cols:
                df['fomc_proximity'] = df[f'fomc_meeting_recency'] + df[f'fomc_meeting_anticipation']
        
        logger.info(f"Engineered {len([col for col in df.columns if col not in df.columns])} event features")
        return df


class FeatureScaler(BaseEstimator, TransformerMixin):
    """Custom scaler for financial time series data."""
    
    def __init__(self, method: str = 'robust', feature_groups: Optional[Dict] = None):
        """
        Initialize scaler.
        
        Args:
            method: Scaling method ('robust', 'standard', 'minmax')
            feature_groups: Dictionary mapping group names to feature lists
        """
        self.method = method
        self.feature_groups = feature_groups or {}
        self.scalers = {}
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y=None):
        """Fit scalers for each feature group."""
        if self.feature_groups:
            # Fit separate scalers for each group
            for group_name, features in self.feature_groups.items():
                group_data = X[features]
                scaler = self._create_scaler()
                scaler.fit(group_data)
                self.scalers[group_name] = scaler
        else:
            # Fit single scaler for all features
            scaler = self._create_scaler()
            scaler.fit(X)
            self.scalers['all'] = scaler
        
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scalers."""
        if not self.fitted:
            raise ValueError("Scaler must be fitted before transform")
        
        X_scaled = X.copy()
        
        if self.feature_groups:
            # Transform each group separately
            for group_name, features in self.feature_groups.items():
                if group_name in self.scalers:
                    X_scaled[features] = self.scalers[group_name].transform(X[features])
        else:
            # Transform all features together
            X_scaled = self.scalers['all'].transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        return X_scaled
    
    def _create_scaler(self):
        """Create appropriate scaler based on method."""
        if self.method == 'robust':
            return RobustScaler()
        elif self.method == 'standard':
            return StandardScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.method}")


class FeatureProcessor:
    """Main feature processing pipeline for DeepScalper."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.technical_indicators = TechnicalIndicators()
        self.event_engineer = EventFeatureEngineer(
            config.get('events', {}).get('event_types', [])
        )
        self.scaler = None
        
    def process_features(self, df: pd.DataFrame, fit_scaler: bool = True) -> pd.DataFrame:
        """
        Process features for a dataset.
        
        Args:
            df: Input DataFrame with OHLCV and event data
            fit_scaler: Whether to fit the scaler (True for training data)
            
        Returns:
            Processed DataFrame with engineered features
        """
        df = df.copy()
        
        # 1. Compute technical indicators
        if self.config['data'].get('technical_indicators', True):
            df = self.technical_indicators.compute_all_indicators(df)
        
        # 2. Engineer event features
        if self.config['data'].get('event_features', True):
            df = self.event_engineer.engineer_event_features(df)
        
        # 3. Create feature groups for scaling
        feature_groups = self._create_feature_groups(df)
        
        # 4. Normalize features
        if self.config['data'].get('normalize_features', True):
            df = self._normalize_features(df, feature_groups, fit_scaler)
        
        # 5. Handle missing values
        df = self._handle_missing_values(df)
        
        logger.info(f"Processed features: {df.shape[1]} columns")
        return df
    
    def _create_feature_groups(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Create feature groups for separate scaling."""
        groups = {
            'ohlcv': ['open', 'high', 'low', 'close', 'volume'],
            'technical': [col for col in df.columns if col.startswith(('z', 'zd_'))],
            'event': [col for col in df.columns if any(
                event_type in col for event_type in ['fomc', 'treasury', 'economic']
            )],
            'engineered': [col for col in df.columns if col in [
                'event_intensity', 'event_clustering', 'fomc_proximity'
            ]]
        }
        
        # Filter to existing columns
        for group_name, features in groups.items():
            groups[group_name] = [f for f in features if f in df.columns]
        
        return groups
    
    def _normalize_features(self, df: pd.DataFrame, feature_groups: Dict, fit_scaler: bool) -> pd.DataFrame:
        """Normalize features using appropriate scalers."""
        # Identify features to scale (exclude timestamp, symbol, etc.)
        exclude_cols = ['timestamp', 'symbol', 'source_file']
        scale_cols = [col for col in df.columns if col not in exclude_cols]
        
        if not scale_cols:
            logger.warning("No features to scale")
            return df
        
        # Create scaler if not exists
        if self.scaler is None:
            self.scaler = FeatureScaler(
                method='robust',  # Robust scaling for financial data
                feature_groups={k: v for k, v in feature_groups.items() if v}
            )
        
        # Fit and transform
        if fit_scaler:
            self.scaler.fit(df[scale_cols])
            df[scale_cols] = self.scaler.transform(df[scale_cols])
        else:
            if not self.scaler.fitted:
                raise ValueError("Scaler not fitted, cannot transform")
            df[scale_cols] = self.scaler.transform(df[scale_cols])
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in features."""
        # Forward fill for time series
        df = df.ffill()
        
        # Backward fill for any remaining NaNs
        df = df.bfill()
        
        # Fill any remaining NaNs with 0
        df = df.fillna(0)
        
        return df
    
    def get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature names for model input."""
        exclude_cols = ['timestamp', 'symbol', 'source_file']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols


def create_market_features(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """
    Create market-level features for the macro encoder.
    
    Args:
        df: DataFrame with OHLCV and event data
        config: Configuration dictionary
        
    Returns:
        DataFrame with market features
    """
    processor = FeatureProcessor(config)
    return processor.process_features(df)


def create_private_state(position: float, cash: float, time_remaining: float) -> np.ndarray:
    """
    Create private state vector for the agent.
    
    Args:
        position: Current position size
        cash: Current cash balance
        time_remaining: Fraction of trading day remaining (0-1)
        
    Returns:
        Private state vector
    """
    return np.array([position, cash, time_remaining], dtype=np.float32)


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Load sample data
    sample_data = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01', periods=100, freq='1min'),
        'open': np.random.randn(100).cumsum() + 100,
        'high': np.random.randn(100).cumsum() + 102,
        'low': np.random.randn(100).cumsum() + 98,
        'close': np.random.randn(100).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 100)
    })
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Process features
    processor = FeatureProcessor(config)
    processed_df = processor.process_features(sample_data)
    
    print("Feature processing completed!")
    print(f"Original shape: {sample_data.shape}")
    print(f"Processed shape: {processed_df.shape}")
    print(f"Feature columns: {processor.get_feature_names(processed_df)}")
