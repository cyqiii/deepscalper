"""
Prepare test data for fast evaluation.
"""

import os
import sys
import yaml
import time
import logging
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data import load_data
from src.features import FeatureProcessor
from src.data_cache import DataCache

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Prepare test data for fast evaluation."""
    print("🚀 Preparing Test Data for Fast Evaluation")
    print("=" * 50)
    
    start_time = time.time()
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize data cache
    data_cache = DataCache()
    cache_key = data_cache._get_cache_key(config)
    
    print(f"📊 Cache key: {cache_key}")
    
    # Check if data is already cached
    cached_data = data_cache.load_processed_data(cache_key)
    
    if cached_data is not None:
        print("✅ Test data already cached!")
        train_df, val_df, test_df, event_df, feature_processor = cached_data
        
        print(f"📈 Data summary:")
        print(f"   - Train: {len(train_df)} rows")
        print(f"   - Validation: {len(val_df)} rows") 
        print(f"   - Test: {len(test_df)} rows")
        print(f"   - Event data: {len(event_df)} events")
        
        # Calculate feature dimensions
        feature_cols = feature_processor.get_feature_names(test_df)
        market_input_dim = len([col for col in feature_cols if not any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        event_input_dim = len([col for col in feature_cols if any(
            event_type in col for event_type in ['fomc', 'treasury', 'economic']
        )])
        
        print(f"🔧 Feature dimensions:")
        print(f"   - Market features: {market_input_dim}")
        print(f"   - Event features: {event_input_dim}")
        print(f"   - Total features: {len(feature_cols)}")
        
        # Show sample of test data
        print(f"\n📋 Test data sample:")
        print(f"   - Columns: {list(test_df.columns[:5])}...")
        print(f"   - Shape: {test_df.shape}")
        print(f"   - Date range: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}")
        
        # Show feature processor info
        print(f"\n🔧 Feature processor info:")
        print(f"   - Scaler fitted: {hasattr(feature_processor, 'scaler')}")
        print(f"   - Feature names: {len(feature_processor.get_feature_names(test_df))}")
        
        print(f"\n✅ Test data is ready for fast evaluation!")
        print(f"⏱️  Data preparation time: {time.time() - start_time:.2f}s")
        
    else:
        print("❌ No cached data found. Please run training first to generate the cache.")
        print("   Run: python -m src.train --config config.yaml")
    
    print("\n🎯 Next steps:")
    print("   1. Run evaluation: python simple_evaluate.py")
    print("   2. Or use the full evaluator: python -m src.evaluate --config config.yaml --checkpoint checkpoints/best_model.pt")

if __name__ == "__main__":
    main()
