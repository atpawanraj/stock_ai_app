"""
Feature engineering for Stock Forecast AI
Creates technical indicators and features for modeling
"""

import pandas as pd
import numpy as np
import ta
from typing import Optional, Callable
import warnings
warnings.filterwarnings('ignore')

# Try to import StandardScaler for feature normalization
try:
    from sklearn.preprocessing import StandardScaler
    SCALER_AVAILABLE = True
except ImportError:
    SCALER_AVAILABLE = False
    print("Warning: StandardScaler not available. Features will not be normalized.")

# Feature columns for Random Forest models
FEATURE_COLUMNS = [
    "date_ordinal", "day_of_week", "day_of_year",
    "lag_1", "lag_5", "ret_1d",
    "SMA_5", "SMA_20", "SMA_50", "SMA_200",
    "RSI_14", "MACD", "MACD_SIGNAL"
]

def create_technical_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create technical indicators and features from OHLCV data
    
    Args:
        data: DataFrame with OHLCV data
    
    Returns:
        DataFrame with additional technical features
    """
    if data is None or data.empty:
        return data
    
    df = data.copy()
    
    # Ensure we have required columns
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in df.columns for col in required_cols):
        return df
    
    # Price-based features
    df['Price_Range'] = df['High'] - df['Low']
    df['Price_Change'] = df['Close'] - df['Open']
    df['Price_Change_Pct'] = (df['Close'] - df['Open']) / df['Open']
    
    # Moving averages
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # Exponential moving averages
    df['EMA_12'] = df['Close'].ewm(span=12).mean()
    df['EMA_26'] = df['Close'].ewm(span=26).mean()
    
    # Bollinger Bands
    df['BB_Upper'] = df['SMA_20'] + (df['Close'].rolling(window=20).std() * 2)
    df['BB_Lower'] = df['SMA_20'] - (df['Close'].rolling(window=20).std() * 2)
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
    
    # RSI
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    
    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # Stochastic Oscillator
    df['Stoch_K'] = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close']).stoch()
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
    
    # Williams %R
    df['Williams_R'] = ta.momentum.WilliamsRIndicator(df['High'], df['Low'], df['Close']).williams_r()
    
    # Volume indicators
    df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
    
    # ATR (Average True Range)
    df['ATR'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
    
    # ADX (Average Directional Index)
    df['ADX'] = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close']).adx()
    
    # CCI (Commodity Channel Index)
    df['CCI'] = ta.trend.CCIIndicator(df['High'], df['Low'], df['Close']).cci()
    
    # Momentum indicators
    df['ROC'] = ta.momentum.ROCIndicator(df['Close']).roc()
    df['TSI'] = ta.momentum.TSIIndicator(df['Close']).tsi()
    
    # Volatility indicators
    df['Volatility'] = df['Close'].rolling(window=20).std()
    df['Volatility_Ratio'] = df['Volatility'] / df['Close']
    
    # Trend indicators
    df['Trend_Strength'] = np.where(df['Close'] > df['SMA_20'], 1, -1)
    df['Trend_Change'] = df['Trend_Strength'].diff()
    
    # Remove rows with NaN values (from rolling calculations)
    df = df.dropna().reset_index(drop=True)
    
    return df

def create_lag_features(data: pd.DataFrame, lags: list = [1, 2, 3, 5, 10]) -> pd.DataFrame:
    """
    Create lagged features for time series modeling
    
    Args:
        data: DataFrame with features
        lags: List of lag periods to create
    
    Returns:
        DataFrame with lagged features
    """
    if data is None or data.empty:
        return data
    
    df = data.copy()
    
    # Create lagged features for key columns
    key_columns = ['Close', 'Volume', 'RSI', 'MACD']
    
    for col in key_columns:
        if col in df.columns:
            for lag in lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    # Remove rows with NaN values
    df = df.dropna().reset_index(drop=True)
    
    return df

def normalize_features(data: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
    """
    Normalize features for better model performance
    
    Args:
        data: DataFrame with features
        method: Normalization method ('minmax', 'zscore', 'robust')
    
    Returns:
        DataFrame with normalized features
    """
    if data is None or data.empty:
        return data
    
    df = data.copy()
    
    # Columns to normalize (exclude date and target variables)
    exclude_cols = ['Date', 'Close', 'Open', 'High', 'Low', 'Volume']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    if method == 'minmax':
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val != min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val != 0:
                    df[col] = (df[col] - mean_val) / std_val
    
    elif method == 'robust':
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                median_val = df[col].median()
                iqr_val = df[col].quantile(0.75) - df[col].quantile(0.25)
                if iqr_val != 0:
                    df[col] = (df[col] - median_val) / iqr_val
    
    return df

def add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df with columns [Date, Close]. Output df with same rows plus all FEATURE_COLUMNS.
    Use pandas/ta to compute indicators. Drop initial rows with NaNs from rolling windows.
    
    Args:
        df: DataFrame with Date and Close columns
    
    Returns:
        DataFrame with all historical features computed
    """
    if df is None or df.empty:
        return df
    
    # Ensure we have required columns
    if 'Date' not in df.columns or 'Close' not in df.columns:
        raise ValueError("DataFrame must contain 'Date' and 'Close' columns")
    
    # Make a copy to avoid modifying original
    result_df = df.copy()
    
    # Ensure Date is datetime
    result_df['Date'] = pd.to_datetime(result_df['Date'])
    
    # Date-based features
    result_df['date_ordinal'] = result_df['Date'].map(lambda x: x.toordinal())
    result_df['day_of_week'] = result_df['Date'].dt.dayofweek
    result_df['day_of_year'] = result_df['Date'].dt.dayofyear
    
    # Lag features
    result_df['lag_1'] = result_df['Close'].shift(1)
    result_df['lag_5'] = result_df['Close'].shift(5)
    
    # Returns
    result_df['ret_1d'] = result_df['Close'].pct_change()
    
    # Moving averages
    result_df['SMA_5'] = result_df['Close'].rolling(window=5).mean()
    result_df['SMA_20'] = result_df['Close'].rolling(window=20).mean()
    result_df['SMA_50'] = result_df['Close'].rolling(window=50).mean()
    result_df['SMA_200'] = result_df['Close'].rolling(window=200).mean()
    
    # RSI
    result_df['RSI_14'] = ta.momentum.RSIIndicator(result_df['Close'], window=14).rsi()
    
    # MACD
    ema_12 = result_df['Close'].ewm(span=12).mean()
    ema_26 = result_df['Close'].ewm(span=26).mean()
    result_df['MACD'] = ema_12 - ema_26
    result_df['MACD_SIGNAL'] = result_df['MACD'].ewm(span=9).mean()
    
    # Drop rows with NaN values (from rolling windows and lag calculations)
    result_df = result_df.dropna().reset_index(drop=True)
    
    # Ensure all required columns are present
    missing_cols = [col for col in FEATURE_COLUMNS if col not in result_df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns after computation: {missing_cols}")
    
    # Normalize technical features using StandardScaler to prevent large values from dominating
    if SCALER_AVAILABLE:
        try:
            # Select only the feature columns (exclude Date and Close)
            feature_cols = [col for col in FEATURE_COLUMNS if col not in ['Date', 'Close']]
            
            if feature_cols:
                # Create scaler and fit on features
                scaler = StandardScaler()
                features_array = result_df[feature_cols].values
                
                # Handle any remaining NaN values before scaling
                features_array = np.nan_to_num(features_array, nan=0.0)
                
                # Fit and transform features
                features_scaled = scaler.fit_transform(features_array)
                
                # Update the DataFrame with scaled features
                result_df[feature_cols] = features_scaled
                
                # Store the scaler for future use (future predictions need same scaling)
                result_df.attrs['feature_scaler'] = scaler
                
                print(f"Features normalized using StandardScaler: {len(feature_cols)} columns")
            else:
                print("No technical features to normalize")
                
        except Exception as e:
            print(f"Warning: Feature normalization failed: {e}. Using raw features.")
    else:
        print("StandardScaler not available. Using raw features.")
    
    return result_df

def make_future_iterator(df_hist: pd.DataFrame):
    """
    Return a generator-style callable next_step(date) that,
    given the next calendar date (business day or just daily),
    computes a single-row feature frame for that date using the current series (including any prior predictions),
    then returns that features row so a model can predict the next Close.
    After prediction, caller will append the predicted Close to the working series before calling next_step again.
    
    Args:
        df_hist: Historical DataFrame with features (output from add_historical_features)
    
    Returns:
        Callable function that takes a date and returns feature row for that date
    """
    if df_hist is None or df_hist.empty:
        raise ValueError("Historical DataFrame cannot be empty")
    
    # Ensure we have the required columns
    required_cols = ['Date', 'Close'] + FEATURE_COLUMNS
    missing_cols = [col for col in required_cols if col not in df_hist.columns]
    if missing_cols:
        raise ValueError(f"Historical DataFrame missing required columns: {missing_cols}")
    
    # Create a working copy that we'll update as we iterate
    working_series = df_hist.copy()
    
    def next_step(next_date):
        """
        Compute features for the next date based on current working series
        
        Args:
            next_date: Next date to compute features for (datetime or date string)
        
        Returns:
            Single-row DataFrame with features for the next date
        """
        # Convert next_date to datetime if it's a string
        if isinstance(next_date, str):
            next_date = pd.to_datetime(next_date)
        
        # Create a temporary row for the next date
        temp_row = pd.DataFrame({
            'Date': [next_date],
            'Close': [np.nan]  # Will be filled after prediction
        })
        
        # Append to working series temporarily
        temp_working = pd.concat([working_series, temp_row], ignore_index=True)
        
        # Compute features for the new row
        # Date-based features
        date_ordinal = next_date.toordinal()
        day_of_week = next_date.dayofweek
        day_of_year = next_date.dayofyear
        
        # Get the last known Close price for lag calculations
        last_close = working_series['Close'].iloc[-1]
        
        # Lag features (using last known values)
        lag_1 = last_close
        lag_5 = working_series['Close'].iloc[-5] if len(working_series) >= 5 else last_close
        
        # Returns (using last known value)
        ret_1d = (last_close - working_series['Close'].iloc[-2]) / working_series['Close'].iloc[-2] if len(working_series) >= 2 else 0
        
        # Moving averages (using last known values)
        sma_5 = working_series['Close'].tail(5).mean() if len(working_series) >= 5 else last_close
        sma_20 = working_series['Close'].tail(20).mean() if len(working_series) >= 20 else last_close
        sma_50 = working_series['Close'].tail(50).mean() if len(working_series) >= 50 else last_close
        sma_200 = working_series['Close'].tail(200).mean() if len(working_series) >= 200 else last_close
        
        # RSI (simplified calculation for single point)
        if len(working_series) >= 14:
            price_changes = working_series['Close'].tail(14).diff().dropna()
            gains = price_changes.where(price_changes > 0, 0)
            losses = -price_changes.where(price_changes < 0, 0)
            avg_gain = gains.mean()
            avg_loss = losses.mean()
            if avg_loss != 0:
                rs = avg_gain / avg_loss
                rsi_14 = 100 - (100 / (1 + rs))
            else:
                rsi_14 = 100
        else:
            rsi_14 = 50  # Neutral value if insufficient data
        
        # MACD (using last known values)
        if len(working_series) >= 26:
            ema_12 = working_series['Close'].ewm(span=12).mean().iloc[-1]
            ema_26 = working_series['Close'].ewm(span=26).mean().iloc[-1]
            macd = ema_12 - ema_26
            
            # MACD signal (simplified)
            if len(working_series) >= 35:  # Need 26 + 9 for signal
                macd_series = working_series['MACD'].tail(9)
                macd_signal = macd_series.mean()
            else:
                macd_signal = macd
        else:
            macd = 0
            macd_signal = 0
        
        # Create feature row
        feature_row = pd.DataFrame({
            'Date': [next_date],
            'Close': [np.nan],  # Will be filled by caller
            'date_ordinal': [date_ordinal],
            'day_of_week': [day_of_week],
            'day_of_year': [day_of_year],
            'lag_1': [lag_1],
            'lag_5': [lag_5],
            'ret_1d': [ret_1d],
            'SMA_5': [sma_5],
            'SMA_20': [sma_20],
            'SMA_50': [sma_50],
            'SMA_200': [sma_200],
            'RSI_14': [rsi_14],
            'MACD': [macd],
            'MACD_SIGNAL': [macd_signal]
        })
        
        # Apply the same scaling to future features if scaler is available
        if SCALER_AVAILABLE and hasattr(working_series, 'attrs') and 'feature_scaler' in working_series.attrs:
            try:
                scaler = working_series.attrs['feature_scaler']
                feature_cols = [col for col in FEATURE_COLUMNS if col not in ['Date', 'Close']]
                
                if feature_cols:
                    # Get features to scale
                    features_to_scale = feature_row[feature_cols].values
                    
                    # Handle any NaN values
                    features_to_scale = np.nan_to_num(features_to_scale, nan=0.0)
                    
                    # Apply the same scaling transformation
                    features_scaled = scaler.transform(features_to_scale)
                    
                    # Update the feature row with scaled values
                    feature_row[feature_cols] = features_scaled
                    
            except Exception as e:
                print(f"Warning: Future feature scaling failed: {e}. Using raw features.")
        
        return feature_row
    
    # Return the callable function
    return next_step
