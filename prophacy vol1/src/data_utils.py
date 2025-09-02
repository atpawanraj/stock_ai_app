"""
Data utilities for Stock Forecast AI
Handles data loading, cleaning, and preparation
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, date
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Ticker mapping for user-friendly names
TICKER_MAP = {
    "Tata Motors": "TATAMOTORS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "Tesla": "TSLA",
    "Apple": "AAPL",
}

# Data directory path
DATA_DIR = Path("data")

# --- BEGIN PATCH ---
def load_stock_csv(symbol: str, data_dir: str = "data") -> pd.DataFrame:
    """
    Load CSV: expects Date, Close, Open, High, Low, Volume (case-insensitive).
    Returns a DataFrame indexed by Date with float columns in *rupees*.
    """
    path = os.path.join(data_dir, f"{symbol}.csv")
    df = pd.read_csv(path)

    # normalize column names
    df.columns = [c.strip().title() for c in df.columns]
    if "Adj Close" in df.columns and "Close" not in df.columns:
        df.rename(columns={"Adj Close": "Close"}, inplace=True)

    # coerce types
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Close", "Open", "High", "Low", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # clean & sort
    df = df.dropna(subset=["Date", "Close"]).drop_duplicates("Date").sort_values("Date")
    df = df.set_index("Date")

    return df

def make_actual_series(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Return Close in rupees for [start, end]."""
    s = df["Close"].loc[start:end].astype(float)
    s.name = "Close"
    return s

def split_historical_actual(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """historical ≤2019-12-31, actual 2020-01-01..2025-12-31"""
    hist = df["Close"].loc[: "2019-12-31"].astype(float)
    actual = df["Close"].loc["2020-01-01":"2025-12-31"].astype(float)
    return hist, actual

def to_series_aligned(values, index: pd.DatetimeIndex | None) -> pd.Series | None:
    """
    Convert model outputs to a float Series aligned to index (if provided).
    Returns None if values is None.
    """
    if values is None:
        return None
    s = pd.Series(values)
    # if it's a DF with a yhat column, grab it
    if isinstance(values, pd.DataFrame):
        for col in ["yhat", "pred", "Close"]:
            if col in values.columns:
                s = values[col]
                break
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if isinstance(s.index, pd.DatetimeIndex) and index is not None:
        s = s.reindex(index)
    return s.dropna()

def is_log_space(s: pd.Series) -> bool:
    """Heuristic: real Tata Motors prices shouldn't be all between 3 and 10."""
    return s.max() < 20 and s.min() > 2
# --- END PATCH ---

def load_stock_data(symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
    """
    Load stock data from Yahoo Finance
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL')
        start_date: Start date for data
        end_date: End date for data
    
    Returns:
        DataFrame with OHLCV data
    """
    try:
        # Convert dates to datetime if needed
        if isinstance(start_date, date):
            start_date = datetime.combine(start_date, datetime.min.time())
        if isinstance(end_date, date):
            end_date = datetime.combine(end_date, datetime.min.time())
        
        # Download data
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date)
        
        if data.empty:
            return None
        
        # Reset index to make date a column
        data = data.reset_index()
        
        # Ensure we have the required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            return None
        
        return data
        
    except Exception as e:
        print(f"Error loading data for {symbol}: {e}")
        return None

def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare and clean the data for modeling
    
    Args:
        data: Raw stock data DataFrame
    
    Returns:
        Cleaned and prepared DataFrame
    """
    if data is None or data.empty:
        return data
    
    # Make a copy to avoid modifying original
    df = data.copy()
    
    # Ensure date column is datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    # Remove any rows with missing values
    df = df.dropna()
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Add basic features
    df['Returns'] = df['Close'].pct_change()
    
    # Remove first row (NaN from pct_change)
    df = df.dropna().reset_index(drop=True)
    
    return df

def validate_data(data: pd.DataFrame) -> bool:
    """
    Validate that data meets minimum requirements for modeling
    
    Args:
        data: DataFrame to validate
    
    Returns:
        True if data is valid, False otherwise
    """
    if data is None or data.empty:
        return False
    
    # Check minimum data points
    if len(data) < 30:
        return False
    
    # Check required columns
    required_cols = ['Date', 'Close']
    if not all(col in data.columns for col in required_cols):
        return False
    
    # Check for missing values in critical columns
    if data[['Date', 'Close']].isnull().any().any():
        return False
    
    return True

def load_prices_csv(ticker: str) -> pd.DataFrame:
    """
    Load pre-downloaded CSV from data/{ticker}.csv.
    Expect columns: Date, Close. Return DataFrame with Date (datetime), Close (float), sorted ascending.
    Raise FileNotFoundError with a helpful message if missing.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TATAMOTORS.NS')
    
    Returns:
        DataFrame with Date (datetime) and Close (float) columns, sorted ascending
    
    Raises:
        FileNotFoundError: If the CSV file is not found
    """
    # Use the new load_stock_csv function
    df = load_stock_csv(ticker, str(DATA_DIR))
    
    # Reset index to make Date a column (to maintain compatibility with existing code)
    df = df.reset_index()
    
    return df

def slice_date(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    Return a copy filtered between start and end (inclusive).
    
    Args:
        df: DataFrame with Date column
        start: Start date string in YYYY-MM-DD format
        end: End date string in YYYY-MM-DD format
    
    Returns:
        Filtered DataFrame copy
    """
    if df is None or df.empty:
        return df
    
    # Convert date strings to datetime
    start_date = pd.to_datetime(start)
    end_date = pd.to_datetime(end)
    
    # Filter data between start and end dates (inclusive)
    mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
    filtered_df = df[mask].copy()
    
    # Reset index
    filtered_df = filtered_df.reset_index(drop=True)
    
    return filtered_df

# NOTE: Log transformation functions commented out since we're keeping prices in original rupee scale
# def is_log_transformed(df: pd.DataFrame) -> bool:
#     """
#     Check if a DataFrame has log-transformed Close prices
#     
#     Args:
#         df: DataFrame to check
#     
#     Returns:
#         True if Close prices are log-transformed, False otherwise
#     """
#     return hasattr(df, 'attrs') and df.attrs.get('log_transformed', False)

# def inverse_log_transform(predictions: np.ndarray, df: pd.DataFrame) -> np.ndarray:
#     """
#     Inverse log transform predictions back to original price scale
#     
#     Args:
#         predictions: Array of log-scale predictions
#         df: Original DataFrame with log transformation metadata
#     
#     Returns:
#         Array of predictions in original price scale
#     """
#     if not is_log_transformed(df):
#         print("Warning: DataFrame not log-transformed. Returning predictions as-is.")
#         return predictions
#     
#     try:
#         # Apply inverse log transformation: exp(predictions)
#         original_scale_predictions = np.exp(predictions)
#         
#         print(f"Inverse log transform applied: {len(predictions)} predictions converted to original scale")
#         print(f"Log scale range: {predictions.min():.4f} to {predictions.max():.4f}")
#         print(f"Original scale range: {original_scale_predictions.min():.2f} to {original_scale_predictions.max():.2f}")
#         
#         return original_scale_predictions
#         
#     except Exception as e:
#         print(f"Warning: Inverse log transform failed: {e}. Returning log-scale predictions.")
#         return predictions

# def inverse_log_transform_df(predictions_df: pd.DataFrame, original_df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Inverse log transform predictions DataFrame back to original price scale
#     
#     Args:
#         predictions_df: DataFrame with prediction columns (e.g., 'rf_pred', 'prophet_pred', 'blend_pred')
#         original_df: Original DataFrame with log transformation metadata
#     
#     Returns:
#         DataFrame with predictions converted to original price scale
#     """
#     if not is_log_transformed(original_df):
#         print("Warning: Original DataFrame not log-transformed. Returning predictions as-is.")
#         print("Warning: No original_df provided or inverse_log_transform_df unavailable. Data may be in log scale.")
#         return predictions_df
#     
#     try:
#         # Make a copy to avoid modifying original
#         result_df = predictions_df.copy()
#         
#         # Find prediction columns (columns that contain 'pred' in their name)
#         pred_columns = [col for col in result_df.columns if 'pred' in col.lower()]
#         
#         if not pred_columns:
#             print("Warning: No prediction columns found for inverse transformation.")
#             return result_df
#         
#         # Apply inverse log transform to each prediction column
#         for col in pred_columns:
#             if col in result_df.columns and result_df[col].dtype in ['float64', 'float32']:
#                 result_df[col] = inverse_log_transform(result_df[col].values, original_df)
#         
#         # Also transform uncertainty bands if they exist
#         uncertainty_cols = [col for col in result_df.columns if any(x in col.lower() for x in ['min', 'max', 'lower', 'upper'])]
#         for col in uncertainty_cols:
#             if col in result_df.columns and result_df[col].dtype in ['float64', 'float32']:
#         #         result_df[col] = inverse_log_transform(result_df[col].values, original_df)
#         
#         print(f"Applied inverse log transform to {len(pred_columns)} prediction columns and {len(uncertainty_cols)} uncertainty columns")
#         
#         return result_df
#         
#     except Exception as e:
#         print(f"Warning: DataFrame inverse log transform failed: {e}. Returning original predictions.")
#         return predictions_df

# def get_log_transform_info(df: pd.DataFrame) -> dict:
#     """
#     Get information about log transformation applied to a DataFrame
#     
#     Args:
#         df: DataFrame to check
#     
#     Returns:
#         Dictionary with log transformation information
#     """
#     if not is_log_transformed(df):
#         return {'log_transformed': False}
#     
#     info = {
#         'log_transformed': True,
#         'original_close_mean': df.attrs.get('original_close_mean', 'Unknown'),
#         'summary': 'Log transformation functions commented out since we\'re keeping prices in original rupee scale'
#     }
#     
#     return info
