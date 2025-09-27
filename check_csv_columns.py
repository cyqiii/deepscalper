"""
Script to check the actual column names in the CSV files.
"""

import os
import pandas as pd
import glob

def check_csv_columns(data_path):
    """Check the column names in CSV files."""
    print(f"Checking CSV files in: {data_path}")
    print("=" * 60)
    
    # Find all CSV files
    csv_files = glob.glob(os.path.join(data_path, "*.csv"))
    
    if not csv_files:
        print("No CSV files found!")
        return
    
    for file_path in csv_files:
        filename = os.path.basename(file_path)
        print(f"\nFile: {filename}")
        print("-" * 40)
        
        try:
            # Read just the first few rows to check columns
            df = pd.read_csv(file_path, nrows=5)
            
            print(f"Columns ({len(df.columns)}):")
            for i, col in enumerate(df.columns):
                print(f"  {i+1:2d}. {col}")
            
            print(f"\nFirst few rows:")
            print(df.head(2).to_string())
            
        except Exception as e:
            print(f"Error reading file: {e}")

if __name__ == "__main__":
    data_path = r"N:\pm\mcgls\data\fut\30day_test_formc"
    check_csv_columns(data_path)
