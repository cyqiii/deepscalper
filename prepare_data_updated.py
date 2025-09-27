"""
Updated data preparation script for DeepScalper Treasury futures trading.

This script processes futures data from the N drive with the actual column structure
and prepares it for training/testing.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import glob
import logging
from typing import List, Dict, Tuple, Optional
import yaml

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FuturesDataPreparer:
    """Prepares futures data for DeepScalper training."""
    
    def __init__(self, data_path: str, output_path: str = "data"):
        """
        Initialize data preparer.
        
        Args:
            data_path: Path to futures data directory
            output_path: Path to output directory
        """
        self.data_path = data_path
        self.output_path = output_path
        self.symbols = ['ES', 'FV', 'TU', 'TY', 'UB', 'US', 'UT']
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        logger.info(f"Initialized data preparer: {data_path} -> {output_path}")
    
    def load_futures_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load futures data for all symbols.
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        logger.info("Loading futures data...")
        
        futures_data = {}
        
        for symbol in self.symbols:
            # Look for CSV files matching the symbol
            pattern = os.path.join(self.data_path, f"{symbol}.csv")
            if not os.path.exists(pattern):
                logger.warning(f"File not found for symbol {symbol}: {pattern}")
                continue
            
            file_path = pattern
            logger.info(f"Loading {symbol} from {file_path}")
            
            try:
                df = pd.read_csv(file_path)
                
                # Convert to standard OHLCV format
                df = self._convert_to_ohlcv(df, symbol)
                
                if df.empty:
                    logger.warning(f"No data after conversion for {symbol}")
                    continue
                
                futures_data[symbol] = df
                logger.info(f"Loaded {len(df)} rows for {symbol}")
                
            except Exception as e:
                logger.error(f"Error loading {symbol}: {e}")
                continue
        
        logger.info(f"Loaded data for {len(futures_data)} symbols")
        return futures_data
    
    def _convert_to_ohlcv(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Convert the detailed bid/ask data to standard OHLCV format.
        
        Args:
            df: Raw DataFrame with bid/ask data
            symbol: Symbol name
            
        Returns:
            DataFrame with OHLCV format
        """
        logger.info(f"Converting {symbol} to OHLCV format...")
        
        # Create timestamp from Date and Time columns
        df['timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        
        # Calculate OHLCV from bid/ask data
        # Open: Use open bid price (or average of bid/ask)
        df['open'] = (df['Open Bid Price'] + df['Open Ask Price']) / 2
        
        # High: Use high bid price (or average of bid/ask at high)
        df['high'] = (df['High Bid Price'] + df['Ask Price at High Bid']) / 2
        
        # Low: Use low ask price (or average of bid/ask at low)
        df['low'] = (df['Bid Price at Low Ask'] + df['Low Ask Price']) / 2
        
        # Close: Use close bid price (or average of bid/ask at close)
        df['close'] = (df['Close Bid Price'] + df['Close Ask Price']) / 2
        
        # Volume: Use tick count as proxy for volume
        df['volume'] = df['Tick Count']
        
        # Add symbol
        df['symbol'] = symbol
        
        # Select only the columns we need
        ohlcv_df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'symbol']].copy()
        
        # Sort by timestamp
        ohlcv_df = ohlcv_df.sort_values('timestamp').reset_index(drop=True)
        
        # Remove any rows with NaN values
        ohlcv_df = ohlcv_df.dropna()
        
        logger.info(f"Converted {symbol}: {len(ohlcv_df)} rows")
        return ohlcv_df
    
    def create_event_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Create synthetic event data for testing.
        
        Args:
            start_date: Start date for events
            end_date: End date for events
            
        Returns:
            DataFrame with event data
        """
        logger.info("Creating synthetic event data...")
        
        # Create date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        events = []
        
        # FOMC meetings (8 times per year)
        fomc_dates = [
            '2023-01-31', '2023-03-22', '2023-05-03', '2023-06-14',
            '2023-07-26', '2023-09-20', '2023-11-01', '2023-12-13',
            '2024-01-31', '2024-03-20', '2024-05-01', '2024-06-12',
            '2024-07-31', '2024-09-18', '2024-11-06', '2024-12-18'
        ]
        
        for date in fomc_dates:
            if start_date <= date <= end_date:
                events.append({
                    'timestamp': pd.to_datetime(date),
                    'event_type': 'fomc_meeting',
                    'event_value': 1.0,
                    'event_description': 'Federal Open Market Committee Meeting'
                })
        
        # Treasury auctions (weekly)
        auction_dates = pd.date_range(start=start_date, end=end_date, freq='W-TUE')
        for date in auction_dates:
            events.append({
                'timestamp': date,
                'event_type': 'treasury_auction',
                'event_value': np.random.uniform(0.5, 1.5),
                'event_description': 'Treasury Security Auction'
            })
        
        # Economic indicators (monthly)
        indicator_dates = pd.date_range(start=start_date, end=end_date, freq='MS')
        for date in indicator_dates:
            events.append({
                'timestamp': date,
                'event_type': 'economic_indicator',
                'event_value': np.random.uniform(0.8, 1.2),
                'event_description': 'Economic Data Release'
            })
        
        # Create DataFrame
        event_df = pd.DataFrame(events)
        event_df = event_df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Created {len(event_df)} events")
        return event_df
    
    def process_futures_data(self, futures_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Process and combine futures data.
        
        Args:
            futures_data: Dictionary of symbol -> DataFrame
            
        Returns:
            Combined and processed DataFrame
        """
        logger.info("Processing futures data...")
        
        combined_data = []
        
        for symbol, df in futures_data.items():
            logger.info(f"Processing {symbol}...")
            
            # Add technical indicators
            df = self._add_technical_indicators(df)
            
            # Add to combined data
            combined_data.append(df)
        
        # Combine all data
        if combined_data:
            combined_df = pd.concat(combined_data, ignore_index=True)
            combined_df = combined_df.sort_values(['symbol', 'timestamp']).reset_index(drop=True)
        else:
            combined_df = pd.DataFrame()
        
        logger.info(f"Combined data: {len(combined_df)} rows")
        return combined_df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with technical indicators
        """
        # Normalized prices
        df['zopen'] = (df['open'] / df['close'].shift(1)) - 1
        df['zhigh'] = (df['high'] / df['close'].shift(1)) - 1
        df['zlow'] = (df['low'] / df['close'].shift(1)) - 1
        df['zclose'] = (df['close'] / df['close'].shift(1)) - 1
        
        # Moving average ratios
        for k in [5, 10, 15, 20, 25, 30]:
            df[f'zd_{k}'] = (df['close'] / df['close'].rolling(k).mean()) - 1
        
        # Fill NaN values
        df = df.bfill().fillna(0)
        
        return df
    
    def create_time_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/val/test splits based on time.
        
        Args:
            df: Combined DataFrame
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Creating time splits...")
        
        if df.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        
        # Get date range
        start_date = df['timestamp'].min()
        end_date = df['timestamp'].max()
        
        # Calculate split dates
        total_days = (end_date - start_date).days
        train_days = int(total_days * 0.7)
        val_days = int(total_days * 0.15)
        
        train_end = start_date + timedelta(days=train_days)
        val_end = train_end + timedelta(days=val_days)
        
        # Create splits
        train_df = df[df['timestamp'] <= train_end].copy()
        val_df = df[(df['timestamp'] > train_end) & (df['timestamp'] <= val_end)].copy()
        test_df = df[df['timestamp'] > val_end].copy()
        
        logger.info(f"Time splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def save_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, event_df: pd.DataFrame):
        """
        Save processed data to files.
        
        Args:
            train_df: Training data
            val_df: Validation data
            test_df: Test data
            event_df: Event data
        """
        logger.info("Saving processed data...")
        
        # Save futures data
        train_df.to_csv(os.path.join(self.output_path, 'train_futures.csv'), index=False)
        val_df.to_csv(os.path.join(self.output_path, 'val_futures.csv'), index=False)
        test_df.to_csv(os.path.join(self.output_path, 'test_futures.csv'), index=False)
        
        # Save event data
        event_df.to_csv(os.path.join(self.output_path, 'event_data.csv'), index=False)
        
        # Create combined data for easy access
        combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        combined_df.to_csv(os.path.join(self.output_path, 'combined_futures.csv'), index=False)
        
        logger.info(f"Data saved to {self.output_path}")
    
    def update_config(self, config_path: str = "config.yaml"):
        """
        Update configuration file with data paths.
        
        Args:
            config_path: Path to configuration file
        """
        logger.info(f"Updating configuration: {config_path}")
        
        # Load existing config
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = {}
        
        # Update data paths
        if 'data' not in config:
            config['data'] = {}
        
        config['data']['futures_data_path'] = os.path.join(self.output_path, "combined_futures.csv")
        config['data']['event_data_path'] = os.path.join(self.output_path, "event_data.csv")
        
        # Save updated config
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.info("Configuration updated")
    
    def run(self, start_date: str = "2023-01-01", end_date: str = "2024-12-31"):
        """
        Run the complete data preparation pipeline.
        
        Args:
            start_date: Start date for data processing
            end_date: End date for data processing
        """
        logger.info("Starting data preparation pipeline...")
        
        # Load futures data
        futures_data = self.load_futures_data()
        
        if not futures_data:
            logger.error("No futures data loaded!")
            return
        
        # Process futures data
        processed_data = self.process_futures_data(futures_data)
        
        if processed_data.empty:
            logger.error("No processed data!")
            return
        
        # Create time splits
        train_df, val_df, test_df = self.create_time_splits(processed_data)
        
        # Create event data
        event_df = self.create_event_data(start_date, end_date)
        
        # Save data
        self.save_data(train_df, val_df, test_df, event_df)
        
        # Update configuration
        self.update_config()
        
        logger.info("Data preparation completed successfully!")
        
        # Print summary
        print("\n" + "="*50)
        print("DATA PREPARATION SUMMARY")
        print("="*50)
        print(f"Futures symbols processed: {list(futures_data.keys())}")
        print(f"Total data points: {len(processed_data)}")
        print(f"Training data: {len(train_df)} rows")
        print(f"Validation data: {len(val_df)} rows")
        print(f"Test data: {len(test_df)} rows")
        print(f"Event data: {len(event_df)} events")
        print(f"Output directory: {self.output_path}")
        print("="*50)


def main():
    """Main function to run data preparation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare futures data for DeepScalper')
    parser.add_argument('--data_path', type=str, 
                       default=r'N:\pm\mcgls\data\fut\30day_test_formc',
                       help='Path to futures data directory')
    parser.add_argument('--output_path', type=str, default='data',
                       help='Path to output directory')
    parser.add_argument('--start_date', type=str, default='2023-01-01',
                       help='Start date for data processing')
    parser.add_argument('--end_date', type=str, default='2024-12-31',
                       help='End date for data processing')
    
    args = parser.parse_args()
    
    # Create data preparer
    preparer = FuturesDataPreparer(args.data_path, args.output_path)
    
    # Run data preparation
    preparer.run(args.start_date, args.end_date)


if __name__ == "__main__":
    main()
