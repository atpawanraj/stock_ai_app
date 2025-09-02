"""
Data downloader for Stock Forecast AI
Downloads stock data from Yahoo Finance and saves as CSV
"""

import yfinance as yf
import pandas as pd
import argparse
import sys
from datetime import datetime, date
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf

companies = {
    "TATAMOTORS.NS": "Tata Motors",
    "RELIANCE.NS": "Reliance Industries",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "TCS.NS": "Tata Consultancy Services"
}

for ticker, name in companies.items():
    print(f"Downloading {name} ({ticker})...")
    data = yf.download(ticker, start="2000-01-01", end="2025-01-01")
    data.to_csv(f"data/{ticker}.csv")
    print(f"Saved → data/{ticker}.csv")

def download_to_csv(ticker: str, start: str, end: str, out_path: str) -> bool:
    """
    Download stock data from Yahoo Finance and save as CSV
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TATAMOTORS.NS')
        start: Start date in YYYY-MM-DD format
        end: End date in YYYY-MM-DD format
        out_path: Output CSV file path
    
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Downloading data for {ticker} from {start} to {end}...")
        
        # Parse dates
        start_date = datetime.strptime(start, '%Y-%m-%d').date()
        end_date = datetime.strptime(end, '%Y-%m-%d').date()
        
        # Download data using yfinance
        ticker_obj = yf.Ticker(ticker)
        data = ticker_obj.history(start=start_date, end=end_date)
        
        if data.empty:
            print(f"Error: No data found for {ticker} in the specified date range")
            return False
        
        # Reset index to make Date a column
        data = data.reset_index()
        
        # Ensure we have the required columns
        if 'Date' not in data.columns or 'Close' not in data.columns:
            print(f"Error: Required columns not found in downloaded data")
            return False
        
        # Keep only essential columns (Date, Close) and any other available columns
        essential_cols = ['Date', 'Close']
        available_cols = [col for col in essential_cols if col in data.columns]
        
        # Add other common columns if available
        optional_cols = ['Open', 'High', 'Low', 'Volume']
        for col in optional_cols:
            if col in data.columns:
                available_cols.append(col)
        
        # Select columns and sort by date
        data_clean = data[available_cols].copy()
        data_clean = data_clean.sort_values('Date').reset_index(drop=True)
        
        # Ensure Date column is in proper format
        data_clean['Date'] = pd.to_datetime(data_clean['Date']).dt.date
        
        # Create output directory if it doesn't exist
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to CSV
        data_clean.to_csv(out_path, index=False)
        
        print(f"Successfully downloaded {len(data_clean)} records")
        print(f"Data saved to: {out_path}")
        print(f"Columns: {', '.join(available_cols)}")
        print(f"Date range: {data_clean['Date'].min()} to {data_clean['Date'].max()}")
        
        return True
        
    except Exception as e:
        print(f"Error downloading data for {ticker}: {str(e)}")
        return False

def validate_date(date_str: str) -> bool:
    """
    Validate date string format
    
    Args:
        date_str: Date string to validate
    
    Returns:
        True if valid, False otherwise
    """
    try:
        datetime.strptime(date_str, '%Y-%m-%d')
        return True
    except ValueError:
        return False

def main():
    """Main function for CLI interface"""
    parser = argparse.ArgumentParser(
        description='Download stock data from Yahoo Finance and save as CSV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.download_data --ticker AAPL --start 2020-01-01 --end 2024-12-31 --out data/AAPL.csv
  python -m src.download_data --ticker TATAMOTORS.NS --start 2010-01-01 --end 2025-12-31 --out data/TATAMOTORS.NS.csv
  python -m src.download_data --ticker TSLA --start 2023-01-01 --end 2024-01-01 --out data/TSLA.csv
        """
    )
    
    parser.add_argument(
        '--ticker', '-t',
        required=True,
        help='Stock ticker symbol (e.g., AAPL, TATAMOTORS.NS, TSLA)'
    )
    
    parser.add_argument(
        '--start', '-s',
        required=True,
        help='Start date in YYYY-MM-DD format'
    )
    
    parser.add_argument(
        '--end', '-e',
        required=True,
        help='End date in YYYY-MM-DD format'
    )
    
    parser.add_argument(
        '--out', '-o',
        required=True,
        help='Output CSV file path'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    # Validate dates
    if not validate_date(args.start):
        print(f"Error: Invalid start date format: {args.start}. Use YYYY-MM-DD format.")
        sys.exit(1)
    
    if not validate_date(args.end):
        print(f"Error: Invalid end date format: {args.end}. Use YYYY-MM-DD format.")
        sys.exit(1)
    
    # Validate date range
    start_date = datetime.strptime(args.start, '%Y-%m-%d').date()
    end_date = datetime.strptime(args.end, '%Y-%m-%d').date()
    
    if start_date >= end_date:
        print("Error: Start date must be before end date")
        sys.exit(1)
    
    if start_date > date.today():
        print("Error: Start date cannot be in the future")
        sys.exit(1)
    
    # Download data
    success = download_to_csv(args.ticker, args.start, args.end, args.out)
    
    if success:
        print("✅ Download completed successfully!")
        sys.exit(0)
    else:
        print("❌ Download failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
