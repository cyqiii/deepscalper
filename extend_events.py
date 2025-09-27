#!/usr/bin/env python3
"""
Extend the events.csv file with more realistic Treasury futures events.

This script adds FOMC meetings, Treasury auctions, and economic indicators
to create a comprehensive event dataset for DeepScalper training.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def extend_events_data():
    """Extend the events.csv file with more realistic data."""
    
    print("🔄 Extending events data...")
    
    # Load existing events
    try:
        existing_df = pd.read_csv('data/event_data.csv')
        print(f"📊 Loaded {len(existing_df)} existing events")
    except FileNotFoundError:
        existing_df = pd.DataFrame()
        print("📝 No existing events found, creating new file")
    except Exception as e:
        print(f"⚠️  Error loading existing events: {e}")
        existing_df = pd.DataFrame()
    
    # Create extended events for 2025
    events = []
    start_date = pd.to_datetime('2025-01-01')
    end_date = pd.to_datetime('2025-12-31')
    
    print(f"📅 Generating events from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    
    current_date = start_date
    while current_date <= end_date:
        # FOMC meetings (8 times per year on specific dates)
        fomc_dates = [
            '2025-01-29', '2025-03-19', '2025-04-30', '2025-06-11',
            '2025-07-30', '2025-09-17', '2025-10-29', '2025-12-17'
        ]
        
        if current_date.strftime('%Y-%m-%d') in fomc_dates:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 14:00:00'),
                'event_type': 'fomc_meeting',
                'event_value': 1.0,
                'event_description': 'Federal Open Market Committee Meeting'
            })
        
        # Treasury auctions (weekly on Tuesdays)
        if current_date.weekday() == 1:  # Tuesday
            # Different auction types with varying impact
            auction_types = [
                ('treasury_auction', 'Treasury Security Auction', 0.5, 1.2),
                ('treasury_auction', '10-Year Treasury Note Auction', 0.7, 1.0),
                ('treasury_auction', '30-Year Treasury Bond Auction', 0.8, 1.1)
            ]
            
            auction_type, description, min_val, max_val = np.random.choice(
                len(auction_types), p=[0.4, 0.4, 0.2]
            )
            auction_type, description, min_val, max_val = auction_types[auction_type]
            
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 13:00:00'),
                'event_type': auction_type,
                'event_value': np.random.uniform(min_val, max_val),
                'event_description': description
            })
        
        # Economic indicators (monthly on 1st and 15th)
        if current_date.day in [1, 15]:
            indicator_types = [
                ('economic_indicator', 'Non-Farm Payrolls', 0.8, 1.2),
                ('economic_indicator', 'CPI Inflation Data', 0.6, 1.0),
                ('economic_indicator', 'GDP Growth Rate', 0.5, 0.9),
                ('economic_indicator', 'Unemployment Rate', 0.4, 0.8),
                ('economic_indicator', 'Consumer Confidence', 0.3, 0.7)
            ]
            
            indicator_type, description, min_val, max_val = np.random.choice(
                len(indicator_types), p=[0.3, 0.25, 0.2, 0.15, 0.1]
            )
            indicator_type, description, min_val, max_val = indicator_types[indicator_type]
            
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 08:30:00'),
                'event_type': indicator_type,
                'event_value': np.random.uniform(min_val, max_val),
                'event_description': description
            })
        
        current_date += timedelta(days=1)
    
    # Create new events DataFrame
    new_events_df = pd.DataFrame(events)
    print(f"🆕 Generated {len(new_events_df)} new events")
    
    # Combine with existing events
    if not existing_df.empty:
        combined_df = pd.concat([existing_df, new_events_df], ignore_index=True)
        print(f"🔗 Combined with {len(existing_df)} existing events")
    else:
        combined_df = new_events_df
        print("📝 Using only new events")
    
    # Remove duplicates and sort
    original_len = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=['timestamp', 'event_type'])
    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
    
    if len(combined_df) < original_len:
        print(f"🧹 Removed {original_len - len(combined_df)} duplicate events")
    
    # Save extended events
    os.makedirs('data', exist_ok=True)
    combined_df.to_csv('data/event_data.csv', index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("📊 EXTENDED EVENTS SUMMARY")
    print("="*60)
    print(f"Total events: {len(combined_df)}")
    print(f"FOMC meetings: {len(combined_df[combined_df['event_type'] == 'fomc_meeting'])}")
    print(f"Treasury auctions: {len(combined_df[combined_df['event_type'] == 'treasury_auction'])}")
    print(f"Economic indicators: {len(combined_df[combined_df['event_type'] == 'economic_indicator'])}")
    print(f"Date range: {combined_df['timestamp'].min()} to {combined_df['timestamp'].max()}")
    print("="*60)
    
    # Show sample events
    print("\n📋 SAMPLE EVENTS:")
    print(combined_df.head(10).to_string(index=False))
    
    return combined_df

def validate_event_data(events_df):
    """Validate event data structure and content."""
    
    print("\n🔍 Validating event data...")
    
    # Check required columns
    required_cols = ['timestamp', 'event_type', 'event_value', 'event_description']
    missing_cols = [col for col in required_cols if col not in events_df.columns]
    if missing_cols:
        raise ValueError(f"❌ Missing required columns: {missing_cols}")
    
    # Check event types
    valid_types = ['fomc_meeting', 'treasury_auction', 'economic_indicator']
    invalid_types = events_df[~events_df['event_type'].isin(valid_types)]['event_type'].unique()
    if len(invalid_types) > 0:
        print(f"⚠️  Warning: Invalid event types found: {invalid_types}")
    
    # Check event values
    if events_df['event_value'].min() < 0:
        print("⚠️  Warning: Negative event values found")
    
    # Check timestamps
    try:
        pd.to_datetime(events_df['timestamp'])
        print("✅ Timestamp format is valid")
    except:
        raise ValueError("❌ Invalid timestamp format")
    
    print("✅ Event data validation passed!")
    return True

if __name__ == "__main__":
    try:
        # Extend the events data
        events_df = extend_events_data()
        
        # Validate the data
        validate_event_data(events_df)
        
        print("\n🎉 Event data extension completed successfully!")
        print("📁 Updated file: data/event_data.csv")
        
    except Exception as e:
        print(f"\n❌ Error extending events data: {e}")
        raise
