# 📅 Event Data Extension Guide

## **Current Event Data Structure**

The `data/event_data.csv` file currently has these fields:

```csv
timestamp,event_type,event_value,event_description
2024-12-31,economic_indicator,0.840657,Economic Data Release
2025-01-30,fomc_meeting,1.0,Federal Open Market Committee Meeting
2025-01-02,treasury_auction,0.603550,Treasury Security Auction
```

## **Required Fields for Each Event**

### **1. Core Fields (Required)**
- **`timestamp`**: Event date and time (ISO format: YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
- **`event_type`**: Type of event (see supported types below)
- **`event_value`**: Numeric impact/importance (0.0 to 2.0+)
- **`event_description`**: Human-readable description

### **2. Supported Event Types**
```python
# Current supported event types
- "fomc_meeting"           # Federal Open Market Committee meetings
- "treasury_auction"        # Treasury security auctions
- "economic_indicator"     # Economic data releases
```

## **Event Value Guidelines**

### **FOMC Meetings**
- **Value**: `1.0` (highest impact)
- **Description**: "Federal Open Market Committee Meeting"
- **Timing**: Usually 2:00 PM ET on scheduled dates

### **Treasury Auctions**
- **Value**: `0.5 - 1.5` (medium to high impact)
- **Description**: "Treasury Security Auction"
- **Timing**: Various times, typically 1:00 PM ET

### **Economic Indicators**
- **Value**: `0.3 - 1.2` (low to medium impact)
- **Description**: "Economic Data Release"
- **Timing**: Usually 8:30 AM or 10:00 AM ET

## **Extended Event Data Structure**

You can extend the events.csv with additional fields:

```csv
timestamp,event_type,event_value,event_description,market_impact,volatility_impact,expected_direction
2025-01-30 14:00:00,fomc_meeting,1.0,Federal Open Market Committee Meeting,high,high,neutral
2025-01-02 13:00:00,treasury_auction,0.8,10-Year Treasury Note Auction,medium,medium,bearish
2025-01-31 08:30:00,economic_indicator,0.6,Non-Farm Payrolls,high,high,bullish
```

## **Creating Extended Event Data**

### **Method 1: Manual CSV Extension**
```python
import pandas as pd
from datetime import datetime, timedelta

# Load existing events
events_df = pd.read_csv('data/event_data.csv')

# Add new events
new_events = [
    {
        'timestamp': '2025-02-15 14:00:00',
        'event_type': 'fomc_meeting',
        'event_value': 1.0,
        'event_description': 'Federal Open Market Committee Meeting'
    },
    {
        'timestamp': '2025-02-20 13:00:00',
        'event_type': 'treasury_auction',
        'event_value': 0.9,
        'event_description': '30-Year Treasury Bond Auction'
    }
]

# Add to existing data
new_df = pd.DataFrame(new_events)
extended_df = pd.concat([events_df, new_df], ignore_index=True)

# Save extended data
extended_df.to_csv('data/event_data.csv', index=False)
```

### **Method 2: Programmatic Event Generation**
```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_extended_events(start_date, end_date):
    """Create extended event data with realistic Treasury futures events."""
    
    events = []
    current_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    while current_date <= end_date:
        # FOMC meetings (8 times per year)
        if current_date.day == 30 and current_date.month in [1, 3, 5, 6, 7, 9, 11, 12]:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 14:00:00'),
                'event_type': 'fomc_meeting',
                'event_value': 1.0,
                'event_description': 'Federal Open Market Committee Meeting'
            })
        
        # Treasury auctions (weekly)
        if current_date.weekday() == 1:  # Tuesday
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 13:00:00'),
                'event_type': 'treasury_auction',
                'event_value': np.random.uniform(0.5, 1.2),
                'event_description': 'Treasury Security Auction'
            })
        
        # Economic indicators (monthly)
        if current_date.day == 1:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 08:30:00'),
                'event_type': 'economic_indicator',
                'event_value': np.random.uniform(0.3, 1.0),
                'event_description': 'Economic Data Release'
            })
        
        current_date += timedelta(days=1)
    
    return pd.DataFrame(events)

# Generate extended events
extended_events = create_extended_events('2025-01-01', '2025-12-31')
extended_events.to_csv('data/event_data.csv', index=False)
```

## **Real-World Event Data Sources**

### **1. FOMC Meeting Dates**
- **Source**: Federal Reserve website
- **Frequency**: 8 times per year
- **Impact**: Highest (1.0)
- **Timing**: 2:00 PM ET

### **2. Treasury Auction Schedule**
- **Source**: TreasuryDirect.gov
- **Frequency**: Weekly (Tuesdays)
- **Impact**: Medium-High (0.5-1.2)
- **Timing**: 1:00 PM ET

### **3. Economic Indicators**
- **Source**: Bureau of Labor Statistics, Bureau of Economic Analysis
- **Frequency**: Monthly/Quarterly
- **Impact**: Variable (0.3-1.0)
- **Timing**: 8:30 AM or 10:00 AM ET

## **Event Data Validation**

```python
def validate_event_data(events_df):
    """Validate event data structure and content."""
    
    # Check required columns
    required_cols = ['timestamp', 'event_type', 'event_value', 'event_description']
    missing_cols = [col for col in required_cols if col not in events_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check event types
    valid_types = ['fomc_meeting', 'treasury_auction', 'economic_indicator']
    invalid_types = events_df[~events_df['event_type'].isin(valid_types)]['event_type'].unique()
    if len(invalid_types) > 0:
        print(f"Warning: Invalid event types found: {invalid_types}")
    
    # Check event values
    if events_df['event_value'].min() < 0:
        print("Warning: Negative event values found")
    
    # Check timestamps
    try:
        pd.to_datetime(events_df['timestamp'])
    except:
        raise ValueError("Invalid timestamp format")
    
    print("✅ Event data validation passed!")
    return True

# Validate your event data
events_df = pd.read_csv('data/event_data.csv')
validate_event_data(events_df)
```

## **Quick Extension Script**

Here's a ready-to-use script to extend your events:

```python
# extend_events.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def extend_events_data():
    """Extend the events.csv file with more realistic data."""
    
    # Load existing events
    try:
        existing_df = pd.read_csv('data/event_data.csv')
        print(f"Loaded {len(existing_df)} existing events")
    except:
        existing_df = pd.DataFrame()
        print("No existing events found, creating new file")
    
    # Create extended events for 2025
    events = []
    start_date = pd.to_datetime('2025-01-01')
    end_date = pd.to_datetime('2025-12-31')
    
    current_date = start_date
    while current_date <= end_date:
        # FOMC meetings (8 times per year)
        if current_date.day == 30 and current_date.month in [1, 3, 5, 6, 7, 9, 11, 12]:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 14:00:00'),
                'event_type': 'fomc_meeting',
                'event_value': 1.0,
                'event_description': 'Federal Open Market Committee Meeting'
            })
        
        # Treasury auctions (weekly on Tuesdays)
        if current_date.weekday() == 1:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 13:00:00'),
                'event_type': 'treasury_auction',
                'event_value': np.random.uniform(0.5, 1.2),
                'event_description': 'Treasury Security Auction'
            })
        
        # Economic indicators (monthly on 1st)
        if current_date.day == 1:
            events.append({
                'timestamp': current_date.strftime('%Y-%m-%d 08:30:00'),
                'event_type': 'economic_indicator',
                'event_value': np.random.uniform(0.3, 1.0),
                'event_description': 'Economic Data Release'
            })
        
        current_date += timedelta(days=1)
    
    # Create new events DataFrame
    new_events_df = pd.DataFrame(events)
    
    # Combine with existing events
    if not existing_df.empty:
        combined_df = pd.concat([existing_df, new_events_df], ignore_index=True)
    else:
        combined_df = new_events_df
    
    # Remove duplicates and sort
    combined_df = combined_df.drop_duplicates(subset=['timestamp', 'event_type'])
    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
    
    # Save extended events
    combined_df.to_csv('data/event_data.csv', index=False)
    
    print(f"✅ Extended events data: {len(combined_df)} total events")
    print(f"   - FOMC meetings: {len(combined_df[combined_df['event_type'] == 'fomc_meeting'])}")
    print(f"   - Treasury auctions: {len(combined_df[combined_df['event_type'] == 'treasury_auction'])}")
    print(f"   - Economic indicators: {len(combined_df[combined_df['event_type'] == 'economic_indicator'])}")
    
    return combined_df

if __name__ == "__main__":
    extend_events_data()
```

## **Usage Instructions**

1. **Run the extension script**:
   ```bash
   python extend_events.py
   ```

2. **Or manually add events** to `data/event_data.csv`:
   ```csv
   timestamp,event_type,event_value,event_description
   2025-02-15 14:00:00,fomc_meeting,1.0,Federal Open Market Committee Meeting
   2025-02-20 13:00:00,treasury_auction,0.9,30-Year Treasury Bond Auction
   ```

3. **Validate the data**:
   ```python
   import pandas as pd
   df = pd.read_csv('data/event_data.csv')
   print(df.head())
   print(f"Total events: {len(df)}")
   ```

The system will automatically use the extended event data for training! 🚀
