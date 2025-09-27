# Data Preparation for DeepScalper

This document explains how to prepare your futures data for DeepScalper training and evaluation.

## 📁 Data Requirements

### Futures Data
Your futures data should be in CSV format with the following columns:
- `datetime` (or `timestamp`): ISO 8601 datetime format
- `open`: Opening price
- `high`: High price  
- `low`: Low price
- `close`: Closing price
- `volume`: Trading volume

### Expected File Structure
```
N:\pm\mcgls\data\fut\30day_test_formc\
├─ ES.csv          # E-mini S&P 500 futures
├─ FV.csv          # 5-Year Treasury futures
├─ TU.csv          # 2-Year Treasury futures
├─ TY.csv          # 10-Year Treasury futures
├─ UB.csv          # Ultra 10-Year Treasury futures
├─ US.csv          # 30-Year Treasury futures
└─ UT.csv          # Ultra 30-Year Treasury futures
```

## 🚀 Quick Start

### Option 1: Using the Batch File (Windows)
```cmd
prepare_data.bat
```

### Option 2: Using Python Script
```bash
python prepare_data.py --data_path "N:\pm\mcgls\data\fut\30day_test_formc" --output_path "data"
```

### Option 3: Custom Parameters
```bash
python prepare_data.py \
    --data_path "N:\pm\mcgls\data\fut\30day_test_formc" \
    --output_path "data" \
    --start_date "2023-01-01" \
    --end_date "2024-12-31"
```

## 📊 What the Script Does

### 1. Data Loading
- Loads CSV files for all symbols (ES, FV, TU, TY, UB, US, UT)
- Standardizes column names and formats
- Adds symbol identification

### 2. Technical Indicators
- **Normalized prices**: zopen, zhigh, zlow, zclose
- **Moving average ratios**: zd_5, zd_10, zd_15, zd_20, zd_25, zd_30
- **Total**: 11 technical indicators as per DeepScalper paper

### 3. Event Data Generation
- **FOMC Meetings**: 8 meetings per year
- **Treasury Auctions**: Weekly auctions
- **Economic Indicators**: Monthly releases
- **Event Features**: Hours since/until events, event clustering

### 4. Time Splits
- **Training**: 70% of data (chronological)
- **Validation**: 15% of data
- **Testing**: 15% of data

### 5. Output Files
- `train_futures.csv`: Training data
- `val_futures.csv`: Validation data
- `test_futures.csv`: Test data
- `event_data.csv`: Economic event data
- `combined_futures.csv`: All data combined

## 🔧 Configuration

The script automatically updates `config.yaml` with the correct data paths:

```yaml
data:
  futures_data_path: "data/combined_futures.csv"
  event_data_path: "data/event_data.csv"
```

## 📈 Expected Output

After running the script, you should see:

```
==================================================
DATA PREPARATION SUMMARY
==================================================
Futures symbols processed: ['ES', 'FV', 'TU', 'TY', 'UB', 'US', 'UT']
Total data points: 302400
Training data: 201607 rows
Validation data: 40320 rows
Test data: 60473 rows
Event data: 72 events
Output directory: data
==================================================
```

## 🧪 Testing

To test the data preparation pipeline:

```bash
python test_data_preparation.py
```

This creates sample data and tests the entire pipeline.

## ⚠️ Troubleshooting

### Common Issues

1. **File not found**: Check that your CSV files are in the correct directory
2. **Missing columns**: Ensure your CSV files have the required columns
3. **Date format**: Make sure datetime columns are in ISO 8601 format
4. **Memory issues**: For large datasets, consider processing in chunks

### File Format Requirements

Your CSV files should look like this:
```csv
datetime,open,high,low,close,volume
2023-01-01 09:30:00,100.0,100.5,99.8,100.2,1000
2023-01-01 09:31:00,100.2,100.3,99.9,100.1,1200
...
```

## 🔄 Next Steps

After data preparation:

1. **Review the data**: Check the generated CSV files
2. **Start training**: `python -m src.train --config config.yaml`
3. **Run evaluation**: `python -m src.evaluate --config config.yaml --checkpoint checkpoints/best_model.pt`

## 📝 Notes

- The script creates synthetic event data for testing
- For production use, replace with real economic event data
- The script handles missing data by forward-filling
- All timestamps are converted to UTC for consistency
