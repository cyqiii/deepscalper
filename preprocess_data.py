#!/usr/bin/env python3
"""
Preprocess and cache data for DeepScalper training.

This script preprocesses the data once and caches it for fast training.
"""

import sys
import os
import time
import yaml
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data import load_data
from src.features import FeatureProcessor
from src.data_cache import DataCache

def preprocess_and_cache():
    """Preprocess data and save to cache."""
    print("🚀 DeepScalper Data Preprocessing")
    print("=" * 50)
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize cache
    cache = DataCache()
    cache_key = cache._get_cache_key(config)
    
    print(f"📋 Configuration loaded")
    print(f"🔑 Cache key: {cache_key}")
    
    # Check if already cached
    if cache.load_processed_data(cache_key) is not None:
        print("✅ Data already cached! Use 'python -m src.train' to start training.")
        return
    
    print("🔄 Preprocessing data...")
    start_time = time.time()
    
    # Load raw data
    print("📊 Loading raw data...")
    train_df, val_df, test_df, event_df = load_data('config.yaml')
    
    # Filter to trading hours (7am to 4pm)
    print("⏰ Filtering to trading hours...")
    
    def filter_trading_hours(df):
        if df.empty:
            return df
        
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        df['hour'] = df['timestamp'].dt.hour
        trading_mask = (df['hour'] >= 7) & (df['hour'] <= 16)
        filtered_df = df[trading_mask].copy()
        filtered_df = filtered_df.drop('hour', axis=1)
        
        return filtered_df
    
    train_df = filter_trading_hours(train_df)
    val_df = filter_trading_hours(val_df)
    test_df = filter_trading_hours(test_df)
    
    # Process features
    print("🔧 Processing features...")
    feature_processor = FeatureProcessor(config)
    
    train_df = feature_processor.process_features(train_df, fit_scaler=True)
    val_df = feature_processor.process_features(val_df, fit_scaler=False)
    test_df = feature_processor.process_features(test_df, fit_scaler=False)
    
    # Cache the processed data
    print("💾 Caching processed data...")
    cache.save_processed_data(
        cache_key, train_df, val_df, test_df, event_df, feature_processor
    )
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 50)
    print("✅ DATA PREPROCESSING COMPLETED!")
    print("=" * 50)
    print(f"⏱️  Total time: {total_time:.1f} seconds")
    print(f"📊 Training data: {train_df.shape}")
    print(f"📊 Validation data: {val_df.shape}")
    print(f"📊 Test data: {test_df.shape}")
    print(f"📊 Event data: {event_df.shape}")
    print(f"💾 Cached with key: {cache_key}")
    print("\n🚀 Ready for training! Run: python -m src.train --config config.yaml")

if __name__ == "__main__":
    import pandas as pd
    preprocess_and_cache()
