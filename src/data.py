"""
Data loading and preprocessing for DeepScalper Treasury futures trading.

This module handles loading OHLCV futures data and economic event data,
performing train/val/test splits, and basic preprocessing.
"""

import os
import glob
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import yaml
import logging

logger = logging.getLogger(__name__)


class FuturesDataLoader:
    """Loads and preprocesses Treasury futures OHLCV data."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.data_config = config['data']
        self.symbols = self.data_config['symbols']
        self.bar_size = self.data_config['bar_size']
        
    def load_futures_data(self, data_path: str) -> pd.DataFrame:
        """
        Load futures data from CSV files.
        
        Args:
            data_path: Path pattern to CSV files (supports glob)
            
        Returns:
            Combined DataFrame with OHLCV data
        """
        logger.info(f"Loading futures data from {data_path}")
        
        # Find all matching files
        files = glob.glob(data_path)
        if not files:
            raise FileNotFoundError(f"No files found matching pattern: {data_path}")
        
        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file)
                
                # Standardize column names
                df.columns = df.columns.str.lower()
                if 'datetime' in df.columns:
                    df = df.rename(columns={'datetime': 'timestamp'})
                
                # Ensure timestamp is datetime
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # Add file source for debugging
                df['source_file'] = os.path.basename(file)
                
                dfs.append(df)
                logger.info(f"Loaded {len(df)} rows from {file}")
                
            except Exception as e:
                logger.warning(f"Failed to load {file}: {e}")
                continue
        
        if not dfs:
            raise ValueError("No valid data files found")
        
        # Combine all data
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # Sort by timestamp
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Combined dataset: {len(combined_df)} rows, {len(combined_df.columns)} columns")
        return combined_df
    
    def filter_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter data to target symbols only."""
        if 'symbol' in df.columns:
            original_len = len(df)
            df = df[df['symbol'].isin(self.symbols)]
            logger.info(f"Filtered to target symbols: {len(df)} rows (removed {original_len - len(df)})")
        else:
            logger.warning("No 'symbol' column found, using all data")
        
        return df
    
    def resample_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resample data to target bar size if needed."""
        if self.bar_size == '1min':
            # Already minute data, no resampling needed
            return df
        
        logger.info(f"Resampling to {self.bar_size} bars")
        
        # Group by symbol if multiple symbols
        if 'symbol' in df.columns:
            resampled_dfs = []
            for symbol in df['symbol'].unique():
                symbol_df = df[df['symbol'] == symbol].copy()
                symbol_df = self._resample_single_symbol(symbol_df)
                resampled_dfs.append(symbol_df)
            df = pd.concat(resampled_dfs, ignore_index=True)
        else:
            df = self._resample_single_symbol(df)
        
        return df
    
    def _resample_single_symbol(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resample data for a single symbol."""
        df = df.set_index('timestamp')
        
        # Resample OHLCV data
        resampled = df.resample(self.bar_size).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        # Reset index
        resampled = resampled.reset_index()
        
        return resampled
    
    def create_time_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train/val/test sets based on time.
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        train_start = pd.to_datetime(self.data_config['train_start'])
        train_end = pd.to_datetime(self.data_config['train_end'])
        val_start = pd.to_datetime(self.data_config['val_start'])
        val_end = pd.to_datetime(self.data_config['val_end'])
        test_start = pd.to_datetime(self.data_config['test_start'])
        test_end = pd.to_datetime(self.data_config['test_end'])
        
        # Create masks for each split
        train_mask = (df['timestamp'] >= train_start) & (df['timestamp'] <= train_end)
        val_mask = (df['timestamp'] >= val_start) & (df['timestamp'] <= val_end)
        test_mask = (df['timestamp'] >= test_start) & (df['timestamp'] <= test_end)
        
        train_df = df[train_mask].copy()
        val_df = df[val_mask].copy()
        test_df = df[test_mask].copy()
        
        logger.info(f"Time splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df


class EventDataLoader:
    """Loads and preprocesses economic event data."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.events_config = config.get('events', {})
        self.event_types = self.events_config.get('event_types', ['fomc_meeting', 'treasury_auction', 'economic_indicator'])
        
    def load_event_data(self, event_path: str) -> pd.DataFrame:
        """
        Load economic event data from CSV.
        
        Args:
            event_path: Path to event data CSV
            
        Returns:
            DataFrame with event data
        """
        if not os.path.exists(event_path):
            logger.warning(f"Event data file not found: {event_path}")
            return pd.DataFrame()
        
        logger.info(f"Loading event data from {event_path}")
        
        try:
            df = pd.read_csv(event_path)
            
            # Standardize column names
            df.columns = df.columns.str.lower()
            if 'datetime' in df.columns:
                df = df.rename(columns={'datetime': 'timestamp'})
            
            # Ensure timestamp is datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Filter to target event types
            if 'event_type' in df.columns:
                df = df[df['event_type'].isin(self.event_types)]
            
            logger.info(f"Loaded {len(df)} events")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load event data: {e}")
            return pd.DataFrame()
    
    def create_event_features(self, df: pd.DataFrame, futures_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create event features aligned with futures data timestamps.
        
        Args:
            df: Event data DataFrame
            futures_df: Futures data DataFrame
            
        Returns:
            DataFrame with event features aligned to futures timestamps
        """
        if df.empty:
            logger.warning("No event data available, creating empty event features")
            return self._create_empty_event_features(futures_df)
        
        # Create event features for each futures timestamp
        event_features = []
        
        for _, row in futures_df.iterrows():
            timestamp = row['timestamp']
            features = self._extract_event_features_at_time(df, timestamp)
            event_features.append(features)
        
        # Convert to DataFrame
        event_df = pd.DataFrame(event_features)
        event_df['timestamp'] = futures_df['timestamp'].values
        
        logger.info(f"Created event features: {len(event_df)} rows, {len(event_df.columns)} columns")
        return event_df
    
    def _extract_event_features_at_time(self, event_df: pd.DataFrame, timestamp: pd.Timestamp) -> Dict:
        """Extract event features for a specific timestamp."""
        lookback_hours = self.events_config.get('lookback_hours', 24)
        forward_hours = self.events_config.get('forward_hours', 4)
        
        # Define time windows
        lookback_start = timestamp - timedelta(hours=lookback_hours)
        forward_end = timestamp + timedelta(hours=forward_hours)
        
        # Find events in windows
        past_events = event_df[
            (event_df['timestamp'] >= lookback_start) & 
            (event_df['timestamp'] < timestamp)
        ]
        
        future_events = event_df[
            (event_df['timestamp'] > timestamp) & 
            (event_df['timestamp'] <= forward_end)
        ]
        
        # Create features
        features = {}
        
        # Past event features
        for event_type in self.event_types:
            past_type_events = past_events[past_events['event_type'] == event_type]
            features[f'past_{event_type}_count'] = len(past_type_events)
            features[f'past_{event_type}_hours_ago'] = self._get_hours_since_last(past_type_events, timestamp)
        
        # Future event features
        for event_type in self.event_types:
            future_type_events = future_events[future_events['event_type'] == event_type]
            features[f'future_{event_type}_count'] = len(future_type_events)
            features[f'future_{event_type}_hours_ahead'] = self._get_hours_until_next(future_type_events, timestamp)
        
        # Event intensity features
        features['total_past_events'] = len(past_events)
        features['total_future_events'] = len(future_events)
        
        return features
    
    def _get_hours_since_last(self, events: pd.DataFrame, timestamp: pd.Timestamp) -> float:
        """Get hours since last event of this type."""
        if events.empty:
            return 999.0  # Large value if no past events
        
        last_event_time = events['timestamp'].max()
        hours_ago = (timestamp - last_event_time).total_seconds() / 3600
        return hours_ago
    
    def _get_hours_until_next(self, events: pd.DataFrame, timestamp: pd.Timestamp) -> float:
        """Get hours until next event of this type."""
        if events.empty:
            return 999.0  # Large value if no future events
        
        next_event_time = events['timestamp'].min()
        hours_ahead = (next_event_time - timestamp).total_seconds() / 3600
        return hours_ahead
    
    def _create_empty_event_features(self, futures_df: pd.DataFrame) -> pd.DataFrame:
        """Create empty event features when no event data is available."""
        features = {}
        
        for event_type in self.event_types:
            features[f'past_{event_type}_count'] = 0
            features[f'past_{event_type}_hours_ago'] = 999.0
            features[f'future_{event_type}_count'] = 0
            features[f'future_{event_type}_hours_ahead'] = 999.0
        
        features['total_past_events'] = 0
        features['total_future_events'] = 0
        
        # Create DataFrame with same length as futures data
        event_df = pd.DataFrame([features] * len(futures_df))
        event_df['timestamp'] = futures_df['timestamp'].values
        
        return event_df


def load_data(config_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main function to load and preprocess all data.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        Tuple of (train_df, val_df, test_df, event_df)
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize loaders
    futures_loader = FuturesDataLoader(config)
    event_loader = EventDataLoader(config)
    
    # Load futures data
    futures_data_path = config['data']['futures_data_path']
    futures_df = futures_loader.load_futures_data(futures_data_path)
    
    # Filter symbols
    futures_df = futures_loader.filter_symbols(futures_df)
    
    # Resample if needed
    futures_df = futures_loader.resample_data(futures_df)
    
    # Create time splits
    train_df, val_df, test_df = futures_loader.create_time_splits(futures_df)
    
    # Load and process event data
    event_data_path = config['data']['event_data_path']
    event_df = event_loader.load_event_data(event_data_path)
    
    # Create event features for each split
    if not event_df.empty:
        train_events = event_loader.create_event_features(event_df, train_df)
        val_events = event_loader.create_event_features(event_df, val_df)
        test_events = event_loader.create_event_features(event_df, test_df)
        
        # Combine futures and event data
        train_df = pd.concat([train_df, train_events.drop('timestamp', axis=1)], axis=1)
        val_df = pd.concat([val_df, val_events.drop('timestamp', axis=1)], axis=1)
        test_df = pd.concat([test_df, test_events.drop('timestamp', axis=1)], axis=1)
    else:
        logger.warning("No event data available, using futures data only")
    
    logger.info(f"Final datasets - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return train_df, val_df, test_df, event_df


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = "config.yaml"
    
    train_df, val_df, test_df, event_df = load_data(config_path)
    
    print("Data loading completed successfully!")
    print(f"Train data shape: {train_df.shape}")
    print(f"Val data shape: {val_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    print(f"Event data shape: {event_df.shape}")
