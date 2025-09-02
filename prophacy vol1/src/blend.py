"""
Prediction blending for Stock Forecast AI
Combines predictions from multiple models into a final forecast
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta

def blend_predictions(predictions: Dict) -> pd.DataFrame:
    """
    Blend predictions from multiple models into a final forecast
    
    Args:
        predictions: Dictionary with predictions from different models
    
    Returns:
        DataFrame with blended forecast
    """
    if not predictions:
        return pd.DataFrame()
    
    # Get the first prediction to determine structure
    first_pred = list(predictions.values())[0]
    if first_pred is None or first_pred.empty:
        return pd.DataFrame()
    
    # Create base forecast DataFrame
    forecast_dates = first_pred['Date']
    blended_forecast = pd.DataFrame({'Date': forecast_dates})
    
    # Initialize columns for blending
    blended_forecast['Close'] = 0.0
    blended_forecast['Lower'] = 0.0
    blended_forecast['Upper'] = 0.0
    blended_forecast['Model_Count'] = 0
    
    # Blend predictions from all models
    valid_models = 0
    for model_name, pred_df in predictions.items():
        if pred_df is not None and not pred_df.empty:
            try:
                # Ensure dates match
                if len(pred_df) == len(forecast_dates):
                    # Add predictions to blend
                    blended_forecast['Close'] += pred_df['Close'].fillna(0)
                    blended_forecast['Lower'] += pred_df['Lower'].fillna(0)
                    blended_forecast['Upper'] += pred_df['Upper'].fillna(0)
                    blended_forecast['Model_Count'] += 1
                    valid_models += 1
            except Exception as e:
                print(f"Error blending {model_name}: {e}")
                continue
    
    if valid_models == 0:
        return pd.DataFrame()
    
    # Average the predictions
    blended_forecast['Close'] /= valid_models
    blended_forecast['Lower'] /= valid_models
    blended_forecast['Upper'] /= valid_models
    
    # Add confidence intervals
    blended_forecast['Confidence_Width'] = blended_forecast['Upper'] - blended_forecast['Lower']
    blended_forecast['Model_Count'] = valid_models
    
    return blended_forecast

def weighted_blend_predictions(predictions: Dict, weights: Optional[Dict] = None) -> pd.DataFrame:
    """
    Blend predictions using weighted averaging
    
    Args:
        predictions: Dictionary with predictions from different models
        weights: Dictionary with weights for each model (optional)
    
    Returns:
        DataFrame with weighted blended forecast
    """
    if not predictions:
        return pd.DataFrame()
    
    # Default equal weights if not provided
    if weights is None:
        weights = {model: 1.0 for model in predictions.keys()}
    
    # Normalize weights
    total_weight = sum(weights.values())
    if total_weight == 0:
        return blend_predictions(predictions)  # Fall back to simple average
    
    normalized_weights = {model: weight / total_weight for model, weight in weights.items()}
    
    # Get the first prediction to determine structure
    first_pred = list(predictions.values())[0]
    if first_pred is None or first_pred.empty:
        return pd.DataFrame()
    
    # Create base forecast DataFrame
    forecast_dates = first_pred['Date']
    blended_forecast = pd.DataFrame({'Date': forecast_dates})
    
    # Initialize columns for blending
    blended_forecast['Close'] = 0.0
    blended_forecast['Lower'] = 0.0
    blended_forecast['Upper'] = 0.0
    blended_forecast['Weighted_Sum'] = 0.0
    
    # Blend predictions using weights
    valid_models = 0
    for model_name, pred_df in predictions.items():
        if pred_df is not None and not pred_df.empty and model_name in normalized_weights:
            try:
                weight = normalized_weights[model_name]
                
                # Ensure dates match
                if len(pred_df) == len(forecast_dates):
                    # Add weighted predictions
                    blended_forecast['Close'] += pred_df['Close'].fillna(0) * weight
                    blended_forecast['Lower'] += pred_df['Lower'].fillna(0) * weight
                    blended_forecast['Upper'] += pred_df['Upper'].fillna(0) * weight
                    blended_forecast['Weighted_Sum'] += weight
                    valid_models += 1
            except Exception as e:
                print(f"Error in weighted blending for {model_name}: {e}")
                continue
    
    if valid_models == 0:
        return pd.DataFrame()
    
    # Normalize by total weight
    blended_forecast['Close'] /= blended_forecast['Weighted_Sum']
    blended_forecast['Lower'] /= blended_forecast['Weighted_Sum']
    blended_forecast['Upper'] /= blended_forecast['Weighted_Sum']
    
    # Add confidence intervals
    blended_forecast['Confidence_Width'] = blended_forecast['Upper'] - blended_forecast['Lower']
    blended_forecast['Model_Count'] = valid_models
    
    return blended_forecast

def ensemble_blend_predictions(predictions: Dict, method: str = 'median') -> pd.DataFrame:
    """
    Blend predictions using ensemble methods (median, min, max)
    
    Args:
        predictions: Dictionary with predictions from different models
        method: Ensemble method ('median', 'min', 'max')
    
    Returns:
        DataFrame with ensemble forecast
    """
    if not predictions:
        return pd.DataFrame()
    
    # Get the first prediction to determine structure
    first_pred = list(predictions.values())[0]
    if first_pred is None or first_pred.empty:
        return pd.DataFrame()
    
    # Create base forecast DataFrame
    forecast_dates = first_pred['Date']
    ensemble_forecast = pd.DataFrame({'Date': forecast_dates})
    
    # Collect all predictions for each date
    all_predictions = []
    for model_name, pred_df in predictions.items():
        if pred_df is not None and not pred_df.empty and len(pred_df) == len(forecast_dates):
            all_predictions.append(pred_df)
    
    if not all_predictions:
        return pd.DataFrame()
    
    # Apply ensemble method
    if method == 'median':
        ensemble_forecast['Close'] = np.median([pred['Close'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Lower'] = np.median([pred['Lower'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Upper'] = np.median([pred['Upper'].values for pred in all_predictions], axis=0)
    
    elif method == 'min':
        ensemble_forecast['Close'] = np.min([pred['Close'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Lower'] = np.min([pred['Lower'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Upper'] = np.min([pred['Upper'].values for pred in all_predictions], axis=0)
    
    elif method == 'max':
        ensemble_forecast['Close'] = np.max([pred['Close'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Lower'] = np.max([pred['Lower'].values for pred in all_predictions], axis=0)
        ensemble_forecast['Upper'] = np.max([pred['Upper'].values for pred in all_predictions], axis=0)
    
    # Add metadata
    ensemble_forecast['Method'] = method
    ensemble_forecast['Model_Count'] = len(all_predictions)
    ensemble_forecast['Confidence_Width'] = ensemble_forecast['Upper'] - ensemble_forecast['Lower']
    
    return ensemble_forecast

def calculate_forecast_metrics(blended_forecast: pd.DataFrame, 
                              historical_data: pd.DataFrame) -> Dict:
    """
    Calculate metrics for the blended forecast
    
    Args:
        blended_forecast: Blended forecast DataFrame
        historical_data: Historical data for comparison
    
    Returns:
        Dictionary with forecast metrics
    """
    if blended_forecast.empty or historical_data.empty:
        return {}
    
    try:
        # Get last historical price
        last_historical_price = historical_data['Close'].iloc[-1]
        
        # Calculate forecast statistics
        forecast_prices = blended_forecast['Close'].values
        forecast_changes = np.diff(forecast_prices)
        
        metrics = {
            'forecast_start_price': forecast_prices[0],
            'forecast_end_price': forecast_prices[-1],
            'total_change': forecast_prices[-1] - forecast_prices[0],
            'total_change_pct': ((forecast_prices[-1] - forecast_prices[0]) / forecast_prices[0]) * 100,
            'avg_daily_change': np.mean(forecast_changes),
            'volatility': np.std(forecast_changes),
            'trend_direction': 'Up' if forecast_prices[-1] > forecast_prices[0] else 'Down',
            'confidence_avg': np.mean(blended_forecast['Confidence_Width']),
            'model_count': blended_forecast['Model_Count'].iloc[0] if 'Model_Count' in blended_forecast.columns else 0
        }
        
        return metrics
        
    except Exception as e:
        print(f"Error calculating forecast metrics: {e}")
        return {}

def inverse_error_weights(mae_rf: float, mae_prophet: float) -> tuple[float, float]:
    """
    Calculate inverse error weights for blending based on MAE values.
    Lower MAE gets higher weight.
    
    Args:
        mae_rf: Mean Absolute Error for Random Forest model
        mae_prophet: Mean Absolute Error for Prophet model
    
    Returns:
        Tuple of (rf_weight, prophet_weight) normalized to sum to 1.0
    """
    # Use small epsilon to prevent division by zero
    eps = 1e-6
    
    # Calculate inverse errors (lower MAE = higher weight)
    inv_rf = 1.0 / max(mae_rf, eps)
    inv_pr = 1.0 / max(mae_prophet, eps)
    
    # Normalize weights to sum to 1.0
    total_inv = inv_rf + inv_pr
    rf_weight = inv_rf / total_inv
    prophet_weight = inv_pr / total_inv
    
    return rf_weight, prophet_weight

def make_blend_frame(rf_df: pd.DataFrame, prophet_df: pd.DataFrame, 
                    w_rf: float, w_prophet: float) -> pd.DataFrame:
    """
    Merge on Date; compute blend_pred = w_rf*rf_pred + w_prophet*prophet_pred; 
    also min_pred/max_pred for an uncertainty band.
    
    Args:
        rf_df: DataFrame with Random Forest predictions (Date, rf_pred columns)
        prophet_df: DataFrame with Prophet predictions (Date, prophet_pred columns)
        w_rf: Weight for Random Forest predictions
        w_prophet: Weight for Prophet predictions
    
    Returns:
        DataFrame with Date, blend_pred, min_pred, max_pred columns
    """
    # Import align_on_date here to avoid circular imports
    try:
        from .evals import align_on_date
    except ImportError:
        try:
            from src.evals import align_on_date
        except ImportError:
            raise ImportError("Cannot import align_on_date from evals module")
    
    # Validate inputs
    if rf_df is None or rf_df.empty:
        raise ValueError("Random Forest DataFrame cannot be empty")
    if prophet_df is None or prophet_df.empty:
        raise ValueError("Prophet DataFrame cannot be empty")
    
    # Validate required columns
    if 'Date' not in rf_df.columns or 'rf_pred' not in rf_df.columns:
        raise ValueError("RF DataFrame must contain 'Date' and 'rf_pred' columns")
    if 'Date' not in prophet_df.columns or 'prophet_pred' not in prophet_df.columns:
        raise ValueError("Prophet DataFrame must contain 'Date' and 'prophet_pred' columns")
    
    # Validate weights
    if not (0 <= w_rf <= 1) or not (0 <= w_prophet <= 1):
        raise ValueError("Weights must be between 0 and 1")
    if abs(w_rf + w_prophet - 1.0) > 1e-6:
        print(f"Warning: Weights sum to {w_rf + w_prophet}, normalizing to 1.0")
        total_weight = w_rf + w_prophet
        w_rf /= total_weight
        w_prophet /= total_weight
    
    # Align DataFrames on Date
    aligned_df = align_on_date(rf_df, prophet_df, on='Date')
    
    if aligned_df.empty:
        raise ValueError("No overlapping dates between RF and Prophet predictions")
    
    # Create blend frame
    blend_frame = pd.DataFrame({
        'Date': aligned_df['Date']
    })
    
    # Calculate weighted blend prediction
    blend_frame['blend_pred'] = (
        w_rf * aligned_df['rf_pred'].fillna(0) + 
        w_prophet * aligned_df['prophet_pred'].fillna(0)
    )
    
    # Calculate uncertainty band (min/max of individual predictions)
    blend_frame['min_pred'] = aligned_df[['rf_pred', 'prophet_pred']].min(axis=1)
    blend_frame['max_pred'] = aligned_df[['rf_pred', 'prophet_pred']].max(axis=1)
    
    # Add metadata
    blend_frame['rf_weight'] = w_rf
    blend_frame['prophet_weight'] = w_prophet
    blend_frame['uncertainty_width'] = blend_frame['max_pred'] - blend_frame['min_pred']
    
    # Ensure predictions are non-negative
    blend_frame['blend_pred'] = blend_frame['blend_pred'].clip(lower=0)
    blend_frame['min_pred'] = blend_frame['min_pred'].clip(lower=0)
    blend_frame['max_pred'] = blend_frame['max_pred'].clip(lower=0)
    
    return blend_frame
