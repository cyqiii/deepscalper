"""
Data caching system for DeepScalper to speed up training.

This module caches processed data to avoid reprocessing on every training run.
"""

import os
import pickle
import hashlib
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import logging
from datetime import datetime
import yaml

logger = logging.getLogger(__name__)


class DataCache:
    """Caches processed data to speed up training."""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize data cache.
        
        Args:
            cache_dir: Directory to store cached data
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        logger.info(f"Data cache initialized: {cache_dir}")
    
    def _get_cache_key(self, config: Dict) -> str:
        """Generate cache key based on configuration."""
        # Create a hash of relevant config parameters
        config_str = str(sorted(config.items()))
        return hashlib.md5(config_str.encode()).hexdigest()[:16]
    
    def _get_cache_path(self, cache_key: str, data_type: str) -> str:
        """Get cache file path for a specific data type."""
        return os.path.join(self.cache_dir, f"{cache_key}_{data_type}.pkl")
    
    def save_processed_data(self, 
                           cache_key: str,
                           train_df: pd.DataFrame,
                           val_df: pd.DataFrame, 
                           test_df: pd.DataFrame,
                           event_df: pd.DataFrame,
                           feature_processor) -> None:
        """
        Save processed data to cache.
        
        Args:
            cache_key: Unique cache key
            train_df: Training data
            val_df: Validation data
            test_df: Test data
            event_df: Event data
            feature_processor: Fitted feature processor
        """
        try:
            # Save data
            train_df.to_pickle(self._get_cache_path(cache_key, "train"))
            val_df.to_pickle(self._get_cache_path(cache_key, "val"))
            test_df.to_pickle(self._get_cache_path(cache_key, "test"))
            event_df.to_pickle(self._get_cache_path(cache_key, "events"))
            
            # Save feature processor
            with open(self._get_cache_path(cache_key, "processor"), 'wb') as f:
                pickle.dump(feature_processor, f)
            
            # Save metadata
            metadata = {
                'cache_key': cache_key,
                'created_at': datetime.now().isoformat(),
                'train_shape': train_df.shape,
                'val_shape': val_df.shape,
                'test_shape': test_df.shape,
                'event_shape': event_df.shape
            }
            
            with open(self._get_cache_path(cache_key, "metadata"), 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Data cached successfully: {cache_key}")
            logger.info(f"  Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
            
        except Exception as e:
            logger.error(f"Failed to cache data: {e}")
    
    def load_processed_data(self, cache_key: str) -> Optional[Tuple]:
        """
        Load processed data from cache.
        
        Args:
            cache_key: Cache key to load
            
        Returns:
            Tuple of (train_df, val_df, test_df, event_df, feature_processor) or None
        """
        try:
            # Check if all required files exist
            required_files = ["train", "val", "test", "events", "processor", "metadata"]
            for file_type in required_files:
                if not os.path.exists(self._get_cache_path(cache_key, file_type)):
                    logger.info(f"Cache miss: {file_type} not found for key {cache_key}")
                    return None
            
            # Load data
            train_df = pd.read_pickle(self._get_cache_path(cache_key, "train"))
            val_df = pd.read_pickle(self._get_cache_path(cache_key, "val"))
            test_df = pd.read_pickle(self._get_cache_path(cache_key, "test"))
            event_df = pd.read_pickle(self._get_cache_path(cache_key, "events"))
            
            # Load feature processor
            with open(self._get_cache_path(cache_key, "processor"), 'rb') as f:
                feature_processor = pickle.load(f)
            
            # Load metadata
            with open(self._get_cache_path(cache_key, "metadata"), 'rb') as f:
                metadata = pickle.load(f)
            
            logger.info(f"Data loaded from cache: {cache_key}")
            logger.info(f"  Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
            logger.info(f"  Cached at: {metadata.get('created_at', 'unknown')}")
            
            return train_df, val_df, test_df, event_df, feature_processor
            
        except Exception as e:
            logger.error(f"Failed to load cached data: {e}")
            return None
    
    def clear_cache(self, cache_key: str = None) -> None:
        """
        Clear cache files.
        
        Args:
            cache_key: Specific cache key to clear, or None to clear all
        """
        if cache_key:
            # Clear specific cache
            for file_type in ["train", "val", "test", "events", "processor", "metadata"]:
                cache_path = self._get_cache_path(cache_key, file_type)
                if os.path.exists(cache_path):
                    os.remove(cache_path)
            logger.info(f"Cleared cache for key: {cache_key}")
        else:
            # Clear all cache
            for file in os.listdir(self.cache_dir):
                if file.endswith('.pkl'):
                    os.remove(os.path.join(self.cache_dir, file))
            logger.info("Cleared all cache files")
    
    def list_cache(self) -> Dict:
        """List all cached data."""
        cache_info = {}
        
        for file in os.listdir(self.cache_dir):
            if file.endswith('_metadata.pkl'):
                try:
                    with open(os.path.join(self.cache_dir, file), 'rb') as f:
                        metadata = pickle.load(f)
                    cache_key = metadata.get('cache_key', 'unknown')
                    cache_info[cache_key] = metadata
                except:
                    continue
        
        return cache_info


def create_data_cache(config: Dict) -> DataCache:
    """Create data cache instance."""
    cache_dir = config.get('system', {}).get('cache_dir', 'cache')
    return DataCache(cache_dir)


if __name__ == "__main__":
    # Example usage
    cache = DataCache()
    
    # List existing cache
    cache_info = cache.list_cache()
    print("Existing cache:")
    for key, info in cache_info.items():
        print(f"  {key}: {info}")
