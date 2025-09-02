"""
Model training and prediction for Stock Forecast AI
Includes Prophet with fallback to Auto-ARIMA, plus ML models

Note: Prophet may be heavy to install; we include a runtime fallback to Auto-ARIMA 
if Prophet import or model fit fails.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Import feature columns from features module
try:
    from .features import FEATURE_COLUMNS
    RF_FEATURES = FEATURE_COLUMNS
except ImportError:
    # Fallback if relative import fails
    try:
        from src.features import FEATURE_COLUMNS
        RF_FEATURES = FEATURE_COLUMNS
    except ImportError:
        # Define fallback features if module import fails
        RF_FEATURES = [
            "date_ordinal", "day_of_week", "day_of_year",
            "lag_1", "lag_5", "ret_1d",
            "SMA_5", "SMA_20", "SMA_50", "SMA_200",
            "RSI_14", "MACD", "MACD_SIGNAL"
        ]

# Try to import Prophet, but provide fallback
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Warning: Prophet not available. Will use Auto-ARIMA fallback.")

# Auto-ARIMA import
try:
    from pmdarima import auto_arima
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False
    print("Warning: Auto-ARIMA not available.")

# ML imports
try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("Warning: Scikit-learn not available for ML models.")

def train_models(data: pd.DataFrame, use_arima: bool = True, 
                 use_prophet: bool = True, use_ml: bool = True) -> Dict:
    """
    Train multiple models for stock prediction
    
    Args:
        data: DataFrame with features and target
        use_arima: Whether to use Auto-ARIMA
        use_prophet: Whether to use Prophet
        use_ml: Whether to use ML models
    
    Returns:
        Dictionary containing trained models
    """
    models = {}
    
    if data is None or data.empty:
        return models
    
    # Prepare data for time series models
    ts_data = data[['Date', 'Close']].copy()
    ts_data.columns = ['ds', 'y']  # Prophet format
    
    # Train Prophet model
    if use_prophet and PROPHET_AVAILABLE:
        try:
            prophet_model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                seasonality_mode='multiplicative'
            )
            prophet_model.fit(ts_data)
            models['prophet'] = prophet_model
            print("Prophet model trained successfully")
        except Exception as e:
            print(f"Prophet training failed: {e}")
            if use_arima and ARIMA_AVAILABLE:
                print("Falling back to Auto-ARIMA")
                use_arima = True
    
    # Train Auto-ARIMA model (fallback or primary)
    if use_arima and ARIMA_AVAILABLE:
        try:
            # Use log returns for ARIMA
            log_returns = np.log(data['Close'] / data['Close'].shift(1)).dropna()
            
            arima_model = auto_arima(
                log_returns,
                seasonal=True,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore',
                max_p=5, max_q=5, max_d=2,
                max_P=2, max_Q=2, max_D=1,
                m=5  # Weekly seasonality
            )
            models['arima'] = arima_model
            print("Auto-ARIMA model trained successfully")
        except Exception as e:
            print(f"Auto-ARIMA training failed: {e}")
    
    # Train ML models
    if use_ml and ML_AVAILABLE:
        try:
            # Prepare features for ML
            feature_cols = [col for col in data.columns 
                          if col not in ['Date', 'Close', 'Open', 'High', 'Low', 'Volume']]
            
            if len(feature_cols) > 0:
                X = data[feature_cols].fillna(0)
                y = data['Close']
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, shuffle=False
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train Random Forest
                rf_model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
                rf_model.fit(X_train_scaled, y_train)
                models['random_forest'] = {
                    'model': rf_model,
                    'scaler': scaler,
                    'feature_cols': feature_cols
                }
                
                # Train Gradient Boosting
                gb_model = GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=6,
                    random_state=42
                )
                gb_model.fit(X_train_scaled, y_train)
                models['gradient_boosting'] = {
                    'model': gb_model,
                    'scaler': scaler,
                    'feature_cols': feature_cols
                }
                
                print("ML models trained successfully")
        except Exception as e:
            print(f"ML model training failed: {e}")
    
    return models

def make_predictions(models: Dict, data: pd.DataFrame, 
                    forecast_days: int = 7) -> Dict:
    """
    Make predictions using trained models
    
    Args:
        models: Dictionary of trained models
        data: DataFrame with historical data
        forecast_days: Number of days to forecast
    
    Returns:
        Dictionary with predictions from all models
    """
    if not models or data is None or data.empty:
        return {}
    
    predictions = {}
    
    # Prophet predictions
    if 'prophet' in models:
        try:
            future_dates = pd.DataFrame({
                'ds': pd.date_range(
                    start=data['Date'].max() + timedelta(days=1),
                    periods=forecast_days,
                    freq='D'
                )
            })
            
            prophet_forecast = models['prophet'].predict(future_dates)
            predictions['prophet'] = prophet_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
            predictions['prophet'].columns = ['Date', 'Close', 'Lower', 'Upper']
        except Exception as e:
            print(f"Prophet prediction failed: {e}")
    
    # ARIMA predictions
    if 'arima' in models:
        try:
            # Get the last few values for ARIMA prediction
            last_values = data['Close'].tail(50).values
            
            # Make forecast
            arima_forecast = models['arima'].predict(n_periods=forecast_days)
            
            # Convert log returns back to prices
            last_price = last_values[-1]
            forecast_prices = [last_price]
            
            for ret in arima_forecast:
                next_price = forecast_prices[-1] * np.exp(ret)
                forecast_prices.append(next_price)
            
            # Create forecast DataFrame
            future_dates = pd.date_range(
                start=data['Date'].max() + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )
            
            predictions['arima'] = pd.DataFrame({
                'Date': future_dates,
                'Close': forecast_prices[1:],  # Skip first (last historical price)
                'Lower': [p * 0.95 for p in forecast_prices[1:]],  # Simple confidence interval
                'Upper': [p * 1.05 for p in forecast_prices[1:]]
            })
        except Exception as e:
            print(f"ARIMA prediction failed: {e}")
    
    # ML model predictions
    for model_name in ['random_forest', 'gradient_boosting']:
        if model_name in models:
            try:
                model_info = models[model_name]
                model = model_info['model']
                scaler = model_info['scaler']
                feature_cols = model_info['feature_cols']
                
                # Use last row of data for prediction
                last_features = data[feature_cols].iloc[-1:].fillna(0)
                last_features_scaled = scaler.transform(last_features)
                
                # Make prediction
                prediction = model.predict(last_features_scaled)[0]
                
                # Create simple forecast (assume linear trend)
                future_dates = pd.date_range(
                    start=data['Date'].max() + timedelta(days=1),
                    periods=forecast_days,
                    freq='D'
                )
                
                # Simple trend-based forecast
                trend = (prediction - data['Close'].iloc[-1]) / forecast_days
                forecast_prices = []
                
                for i in range(forecast_days):
                    price = data['Close'].iloc[-1] + trend * (i + 1)
                    forecast_prices.append(max(price, 0))  # Ensure non-negative
                
                predictions[model_name] = pd.DataFrame({
                    'Date': future_dates,
                    'Close': forecast_prices,
                    'Lower': [p * 0.95 for p in forecast_prices],
                    'Upper': [p * 1.05 for p in forecast_prices]
                })
            except Exception as e:
                print(f"{model_name} prediction failed: {e}")
    
    return predictions

def get_model_summary(models: Dict) -> pd.DataFrame:
    """
    Get summary of trained models
    
    Args:
        models: Dictionary of trained models
    
    Returns:
        DataFrame with model summary
    """
    summary = []
    
    for model_name, model in models.items():
        if model_name == 'prophet':
            summary.append({
                'Model': 'Prophet',
                'Type': 'Time Series',
                'Status': 'Trained',
                'Parameters': 'Default'
            })
        elif model_name == 'arima':
            summary.append({
                'Model': 'Auto-ARIMA',
                'Type': 'Time Series',
                'Status': 'Trained',
                'Parameters': str(model.order) + str(model.seasonal_order)
            })
        elif model_name in ['random_forest', 'gradient_boosting']:
            summary.append({
                'Model': model_name.replace('_', ' ').title(),
                'Type': 'Machine Learning',
                'Status': 'Trained',
                'Parameters': f"Features: {len(model['feature_cols'])}"
            })
    
    return pd.DataFrame(summary)

class RandomForestPriceModel:
    """
    Random Forest model for stock price prediction using technical features
    """
    
    def __init__(self, n_estimators: int = 300, random_state: int = 42):
        """
        Initialize Random Forest model
        
        Args:
            n_estimators: Number of trees in the forest
            random_state: Random seed for reproducibility
        """
        if not ML_AVAILABLE:
            raise ImportError("Scikit-learn not available. Cannot create RandomForestPriceModel.")
        
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=None,  # No depth limit
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1  # Use all available cores
        )
        self.is_fitted = False
        self.feature_importance = None
    
    def fit(self, df_with_features: pd.DataFrame) -> None:
        """
        Fit the Random Forest model using features to predict Close price
        
        Args:
            df_with_features: DataFrame with Date, Close, and all RF_FEATURES columns
        """
        if df_with_features is None or df_with_features.empty:
            raise ValueError("Training data cannot be empty")
        
        # Validate required columns
        required_cols = ['Date', 'Close'] + RF_FEATURES
        missing_cols = [col for col in required_cols if col not in df_with_features.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Prepare features and target
        X = df_with_features[RF_FEATURES].fillna(0)
        y = df_with_features['Close']
        
        # Remove rows with any NaN values
        valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
        X_clean = X[valid_mask]
        y_clean = y[valid_mask]
        
        if len(X_clean) == 0:
            raise ValueError("No valid training data after removing NaN values")
        
        # Fit the model
        self.model.fit(X_clean, y_clean)
        self.is_fitted = True
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': RF_FEATURES,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"Random Forest model fitted successfully on {len(X_clean)} samples")
        print(f"Top 5 important features:")
        for _, row in self.feature_importance.head().iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
    
    def predict_recursive(self, df_hist: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        """
        Use make_future_iterator to iteratively predict daily Close from start..end.
        Return DataFrame with Date and rf_pred columns.
        
        Args:
            df_hist: Historical DataFrame with features (output from add_historical_features)
            start: Start date for prediction (YYYY-MM-DD)
            end: End date for prediction (YYYY-MM-DD)
        
        Returns:
            DataFrame with Date and rf_pred columns
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Import make_future_iterator here to avoid circular imports
        try:
            from .features import make_future_iterator
        except ImportError:
            try:
                from src.features import make_future_iterator
            except ImportError:
                raise ImportError("Cannot import make_future_iterator from features module")
        
        # Create future iterator
        next_step_fn = make_future_iterator(df_hist)
        
        # Generate date range (business days)
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        
        # Create business day range
        business_days = pd.bdate_range(start=start_date, end=end_date, freq='B')
        
        if len(business_days) == 0:
            raise ValueError(f"No business days found between {start} and {end}")
        
        # Initialize working series with historical data
        working_series = df_hist.copy()
        predictions = []
        
        # Iteratively predict each day
        for next_date in business_days:
            try:
                # Get features for next date
                features_row = next_step_fn(next_date)
                
                # Make prediction
                X_pred = features_row[RF_FEATURES].fillna(0)
                predicted_close = self.model.predict(X_pred)[0]
                
                # Store prediction
                predictions.append({
                    'Date': next_date,
                    'rf_pred': predicted_close
                })
                
                # Update working series for next iteration
                features_row['Close'] = predicted_close
                working_series = pd.concat([working_series, features_row], ignore_index=True)
                
            except Exception as e:
                print(f"Error predicting for {next_date}: {e}")
                # Use last known price as fallback
                last_price = working_series['Close'].iloc[-1]
                predictions.append({
                    'Date': next_date,
                    'rf_pred': last_price
                })
        
        # Create result DataFrame
        result_df = pd.DataFrame(predictions)
        
        # Ensure we have predictions for all requested dates
        if len(result_df) != len(business_days):
            print(f"Warning: Expected {len(business_days)} predictions, got {len(result_df)}")
        
        # Note: Prices are kept in original rupee scale, no log transformation needed
        print("Random Forest predictions returned in original rupee scale")
        
        return result_df

class TrendModel:
    """
    Wrapper around Prophet with graceful fallback to Auto-ARIMA.
    If Prophet import fails or model.fit raises, use pmdarima.auto_arima.
    """
    
    def __init__(self):
        """Initialize the trend model (Prophet or Auto-ARIMA fallback)"""
        self.model_type = None
        self.prophet_model = None
        self.arima_model = None
        self.is_fitted = False
        self.cutoff_date = None
        
        # Try to use Prophet first
        if PROPHET_AVAILABLE:
            try:
                self.prophet_model = Prophet(
                    daily_seasonality=True,
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    changepoint_prior_scale=0.5
                )
                self.model_type = 'prophet'
                print("Initialized Prophet model")
            except Exception as e:
                print(f"Prophet initialization failed: {e}")
                self.prophet_model = None
        
        # Fallback to Auto-ARIMA if Prophet not available
        if self.model_type is None and ARIMA_AVAILABLE:
            self.model_type = 'arima'
            print("Using Auto-ARIMA as fallback")
        elif self.model_type is None:
            raise RuntimeError("Neither Prophet nor Auto-ARIMA available")
    
    def fit(self, df_hist: pd.DataFrame, cutoff: str) -> None:
        """
        Fit using data strictly <= cutoff date
        
        Args:
            df_hist: Historical DataFrame with Date and Close columns
            cutoff: Cutoff date (YYYY-MM-DD) - use data <= this date
        """
        if df_hist is None or df_hist.empty:
            raise ValueError("Training data cannot be empty")
        
        # Validate required columns
        if 'Date' not in df_hist.columns or 'Close' not in df_hist.columns:
            raise ValueError("DataFrame must contain 'Date' and 'Close' columns")
        
        # Convert cutoff to datetime
        cutoff_date = pd.to_datetime(cutoff)
        self.cutoff_date = cutoff_date
        
        # Filter data to cutoff date
        training_data = df_hist[df_hist['Date'] <= cutoff_date].copy()
        
        if len(training_data) < 30:
            raise ValueError(f"Insufficient training data: {len(training_data)} rows (need at least 30)")
        
        # Sort by date
        training_data = training_data.sort_values('Date').reset_index(drop=True)
        
        if self.model_type == 'prophet':
            try:
                # Prepare data for Prophet
                prophet_data = training_data[['Date', 'Close']].copy()
                prophet_data.columns = ['ds', 'y']
                
                # Fit Prophet model
                self.prophet_model.fit(prophet_data)
                self.is_fitted = True
                print(f"Prophet model fitted successfully on {len(training_data)} samples up to {cutoff}")
                
            except Exception as e:
                print(f"Prophet fitting failed: {e}")
                # Fallback to Auto-ARIMA
                if ARIMA_AVAILABLE:
                    self.model_type = 'arima'
                    print("Falling back to Auto-ARIMA")
                    self.fit(df_hist, cutoff)  # Recursive call with ARIMA
                else:
                    raise RuntimeError("Prophet failed and Auto-ARIMA not available")
        
        elif self.model_type == 'arima':
            try:
                # Use log returns for ARIMA
                log_returns = np.log(training_data['Close'] / training_data['Close'].shift(1)).dropna()
                
                # Fit Auto-ARIMA model
                self.arima_model = auto_arima(
                    log_returns,
                    seasonal=True,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore',
                    max_p=5, max_q=5, max_d=2,
                    max_P=2, max_Q=2, max_D=1,
                    m=5  # Weekly seasonality
                )
                
                self.is_fitted = True
                # Store last training price for ARIMA predictions
                self._last_training_price = training_data['Close'].iloc[-1]
                print(f"Auto-ARIMA model fitted successfully on {len(training_data)} samples up to {cutoff}")
                print(f"Model order: {self.arima_model.order}, Seasonal order: {self.arima_model.seasonal_order}")
                
            except Exception as e:
                raise RuntimeError(f"Auto-ARIMA fitting failed: {e}")
    
    def predict_range(self, start: str, end: str, df_hist: pd.DataFrame = None) -> pd.DataFrame:
        """
        Return DataFrame with Date and prophet_pred columns (or arima_pred if fallback)
        
        Args:
            start: Start date for prediction (YYYY-MM-DD)
            end: End date for prediction (YYYY-MM-DD)
            df_hist: Historical DataFrame to check for log transformation (optional)
        
        Returns:
            DataFrame with Date and prediction columns
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert dates
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        
        # Generate business day range
        business_days = pd.bdate_range(start=start_date, end=end_date, freq='B')
        
        if len(business_days) == 0:
            raise ValueError(f"No business days found between {start} and {end}")
        
        if self.model_type == 'prophet':
            try:
                # Create future dates for Prophet
                future_dates = pd.DataFrame({'ds': business_days})
                
                # Make prediction
                forecast = self.prophet_model.predict(future_dates)
                
                # Create result DataFrame
                result_df = pd.DataFrame({
                    'Date': business_days,
                    'prophet_pred': forecast['yhat'],
                    'prophet_lower': forecast['yhat_lower'],
                    'prophet_upper': forecast['yhat_upper']
                })
                
                # Note: Prices are kept in original rupee scale, no log transformation needed
                print("Prophet predictions returned in original rupee scale")
                
                return result_df
                
            except Exception as e:
                raise RuntimeError(f"Prophet prediction failed: {e}")
        
        elif self.model_type == 'arima':
            try:
                # Make ARIMA prediction
                n_periods = len(business_days)
                arima_forecast = self.arima_model.predict(n_periods=n_periods)
                
                # Convert log returns back to prices
                # We need the last price from training data
                if not hasattr(self, '_last_training_price'):
                    raise ValueError("Model not properly fitted - missing training data reference")
                
                last_price = self._last_training_price
                forecast_prices = [last_price]
                
                for ret in arima_forecast:
                    next_price = forecast_prices[-1] * np.exp(ret)
                    forecast_prices.append(next_price)
                
                # Create result DataFrame
                result_df = pd.DataFrame({
                    'Date': business_days,
                    'arima_pred': forecast_prices[1:],  # Skip first (last training price)
                    'arima_lower': [p * 0.95 for p in forecast_prices[1:]],  # Simple CI
                    'arima_upper': [p * 1.05 for p in forecast_prices[1:]]
                })
                
                # Note: Prices are kept in original rupee scale, no log transformation needed
                print("ARIMA predictions returned in original rupee scale")
                
                return result_df
                
            except Exception as e:
                raise RuntimeError(f"Auto-ARIMA prediction failed: {e}")
        
        else:
            raise RuntimeError(f"Unknown model type: {self.model_type}")

def train_rf_on_cutoff(df_full: pd.DataFrame, cutoff: str) -> RandomForestPriceModel:
    """
    Train Random Forest model on data up to cutoff date
    
    Args:
        df_full: Full DataFrame with features
        cutoff: Cutoff date (YYYY-MM-DD)
    
    Returns:
        Trained RandomForestPriceModel
    """
    # Import add_historical_features here to avoid circular imports
    try:
        from .features import add_historical_features
    except ImportError:
        try:
            from src.features import add_historical_features
        except ImportError:
            raise ImportError("Cannot import add_historical_features from features module")
    
    # Filter data to cutoff date
    cutoff_date = pd.to_datetime(cutoff)
    training_data = df_full[df_full['Date'] <= cutoff_date].copy()
    
    if len(training_data) < 30:
        raise ValueError(f"Insufficient training data: {len(training_data)} rows (need at least 30)")
    
    # Generate features for training data
    training_features = add_historical_features(training_data)
    
    # Create and train model
    rf_model = RandomForestPriceModel()
    rf_model.fit(training_features)
    
    return rf_model

def train_trend_on_cutoff(df_full: pd.DataFrame, cutoff: str) -> TrendModel:
    """
    Train Trend model (Prophet or Auto-ARIMA) on data up to cutoff date
    
    Args:
        df_full: Full DataFrame with Date and Close columns
        cutoff: Cutoff date (YYYY-MM-DD)
    
    Returns:
        Trained TrendModel
    """
    # Filter data to cutoff date
    cutoff_date = pd.to_datetime(cutoff)
    training_data = df_full[df_full['Date'] <= cutoff_date].copy()
    
    if len(training_data) < 30:
        raise ValueError(f"Insufficient training data: {len(training_data)} rows (need at least 30)")
    
    # Create and train model
    trend_model = TrendModel()
    trend_model.fit(training_data, cutoff)
    
    # Store the training data for inverse log transformation
    trend_model.training_data = training_data
    
    return trend_model
