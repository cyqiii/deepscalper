#!/usr/bin/env python3
"""
Cache management script for DeepScalper.

This script helps manage the data cache to speed up training.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_cache import DataCache
import argparse

def main():
    parser = argparse.ArgumentParser(description='Manage DeepScalper data cache')
    parser.add_argument('action', choices=['list', 'clear', 'info'], 
                       help='Action to perform')
    parser.add_argument('--key', type=str, help='Specific cache key (for clear action)')
    
    args = parser.parse_args()
    
    cache = DataCache()
    
    if args.action == 'list':
        print("📁 DeepScalper Data Cache")
        print("=" * 50)
        
        cache_info = cache.list_cache()
        if not cache_info:
            print("No cached data found.")
        else:
            for key, info in cache_info.items():
                print(f"🔑 Cache Key: {key}")
                print(f"   Created: {info.get('created_at', 'unknown')}")
                print(f"   Train: {info.get('train_shape', 'unknown')}")
                print(f"   Val: {info.get('val_shape', 'unknown')}")
                print(f"   Test: {info.get('test_shape', 'unknown')}")
                print(f"   Events: {info.get('event_shape', 'unknown')}")
                print()
    
    elif args.action == 'clear':
        if args.key:
            cache.clear_cache(args.key)
            print(f"✅ Cleared cache for key: {args.key}")
        else:
            cache.clear_cache()
            print("✅ Cleared all cache files")
    
    elif args.action == 'info':
        print("📊 Cache Information")
        print("=" * 30)
        print(f"Cache directory: {cache.cache_dir}")
        
        cache_info = cache.list_cache()
        print(f"Total cached datasets: {len(cache_info)}")
        
        if cache_info:
            total_size = 0
            for file in os.listdir(cache.cache_dir):
                if file.endswith('.pkl'):
                    file_path = os.path.join(cache.cache_dir, file)
                    total_size += os.path.getsize(file_path)
            
            print(f"Total cache size: {total_size / (1024*1024):.1f} MB")

if __name__ == "__main__":
    main()
