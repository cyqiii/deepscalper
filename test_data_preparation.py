"""
Test script for data preparation.

This script tests the data preparation pipeline with sample data.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_futures_data(symbol: str, num_days: int = 30) -> pd.DataFrame:
    """Create sample futures data for testing."""
    logger.info(f"Creating sample data for {symbol}")
    
    # Create date range
    start_date = datetime(2023, 1, 1)
    dates = pd.date_range(start=start_date, periods=num_days * 24 * 60, freq='1min')
    
    # Generate sample OHLCV data
    np.random.seed(42)
    base_price = 100.0
    
    data = []
    current_price = base_price
    
    for i, timestamp in enumerate(dates):
        # Generate price movement
        price_change = np.random.normal(0, 0.001) * current_price
        current_price += price_change
        
        # Generate OHLCV
        open_price = current_price
        high_price = current_price * (1 + abs(np.random.normal(0, 0.002)))
        low_price = current_price * (1 - abs(np.random.normal(0, 0.002)))
        close_price = current_price * (1 + np.random.normal(0, 0.001))
        volume = np.random.randint(1000, 10000)
        
        data.append({
            'datetime': timestamp,
            'open': open_price,
            'high': high_price,
            'low': low_price,
            'close': close_price,
            'volume': volume
        })
    
    return pd.DataFrame(data)


def test_data_preparation():
    """Test the data preparation pipeline."""
    logger.info("Testing data preparation pipeline...")
    
    # Create test data directory
    test_data_path = "test_data"
    os.makedirs(test_data_path, exist_ok=True)
    
    # Create sample data for each symbol
    symbols = ['ES', 'FV', 'TU', 'TY', 'UB', 'US', 'UT']
    
    for symbol in symbols:
        df = create_sample_futures_data(symbol, num_days=30)
        df.to_csv(os.path.join(test_data_path, f"{symbol}_futures.csv"), index=False)
        logger.info(f"Created sample data for {symbol}: {len(df)} rows")
    
    # Test data preparation
    from prepare_data import FuturesDataPreparer
    
    preparer = FuturesDataPreparer(test_data_path, "test_output")
    
    # Load futures data
    futures_data = preparer.load_futures_data()
    logger.info(f"Loaded data for {len(futures_data)} symbols")
    
    # Process data
    processed_data = preparer.process_futures_data(futures_data)
    logger.info(f"Processed data: {len(processed_data)} rows")
    
    # Create time splits
    train_df, val_df, test_df = preparer.create_time_splits(processed_data)
    logger.info(f"Time splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create event data
    event_df = preparer.create_event_data("2023-01-01", "2023-12-31")
    logger.info(f"Event data: {len(event_df)} events")
    
    # Save data
    preparer.save_data(train_df, val_df, test_df, event_df)
    
    # Update config
    preparer.update_config("test_config.yaml")
    
    logger.info("Data preparation test completed successfully!")
    
    # Clean up
    import shutil
    shutil.rmtree(test_data_path)
    shutil.rmtree("test_output")
    if os.path.exists("test_config.yaml"):
        os.remove("test_config.yaml")
    
    logger.info("Test cleanup completed")


if __name__ == "__main__":
    test_data_preparation()
