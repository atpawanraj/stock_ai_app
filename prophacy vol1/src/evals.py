"""
Model evaluation for Stock Forecast AI
Assesses prediction accuracy and model performance
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

def evaluate_models(models: Dict, data: pd.DataFrame) -> Dict:
    """
    Evaluate the performance of trained models
    
    Args:
        models: Dictionary of trained models
        data: DataFrame with historical data and features
    
    Returns:
        Dictionary with evaluation metrics for each model
    """
    if not models or data is None or data.empty:
        return {}
    
    evaluation_results = {}
    
    # Split data for evaluation (use last 20% for testing)
    split_idx = int(len(data) * 0.8)
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    if len(test_data) < 10:  # Need sufficient test data
        return {}
    
    # Evaluate Prophet model
    if 'prophet' in models:
        try:
            prophet_metrics = evaluate_prophet_model(models['prophet'], train_data, test_data)
            evaluation_results['prophet'] = prophet_metrics
        except Exception as e:
            print(f"Prophet evaluation failed: {e}")
    
    # Evaluate ARIMA model
    if 'arima' in models:
        try:
            arima_metrics = evaluate_arima_model(models['arima'], train_data, test_data)
            evaluation_results['arima'] = arima_metrics
        except Exception as e:
            print(f"ARIMA evaluation failed: {e}")
    
    # Evaluate ML models
    for model_name in ['random_forest', 'gradient_boosting']:
        if model_name in models:
            try:
                ml_metrics = evaluate_ml_model(models[model_name], train_data, test_data)
                evaluation_results[model_name] = ml_metrics
            except Exception as e:
                print(f"{model_name} evaluation failed: {e}")
    
    return evaluation_results

def evaluate_prophet_model(prophet_model, train_data: pd.DataFrame, 
                          test_data: pd.DataFrame) -> Dict:
    """
    Evaluate Prophet model performance
    
    Args:
        prophet_model: Trained Prophet model
        train_data: Training data
        test_data: Test data
    
    Returns:
        Dictionary with evaluation metrics
    """
    try:
        # Prepare test data for Prophet
        test_prophet = test_data[['Date', 'Close']].copy()
        test_prophet.columns = ['ds', 'y']
        
        # Make predictions on test data
        predictions = prophet_model.predict(test_prophet)
        
        # Calculate metrics
        actual = test_data['Close'].values
        predicted = predictions['yhat'].values
        
        metrics = calculate_metrics(actual, predicted)
        metrics['model_type'] = 'Prophet'
        
        return metrics
        
    except Exception as e:
        print(f"Prophet evaluation error: {e}")
        return {'model_type': 'Prophet', 'error': str(e)}

def evaluate_arima_model(arima_model, train_data: pd.DataFrame, 
                        test_data: pd.DataFrame) -> Dict:
    """
    Evaluate ARIMA model performance
    
    Args:
        arima_model: Trained ARIMA model
        train_data: Training data
        test_data: Test data
    
    Returns:
        Dictionary with evaluation metrics
    """
    try:
        # Use log returns for ARIMA evaluation
        train_returns = np.log(train_data['Close'] / train_data['Close'].shift(1)).dropna()
        test_returns = np.log(test_data['Close'] / test_data['Close'].shift(1)).dropna()
        
        # Make predictions on test data
        predictions = arima_model.predict(n_periods=len(test_returns))
        
        # Convert back to prices for comparison
        last_train_price = train_data['Close'].iloc[-1]
        actual_prices = test_data['Close'].values[1:]  # Skip first due to return calculation
        
        predicted_prices = [last_train_price]
        for ret in predictions:
            next_price = predicted_prices[-1] * np.exp(ret)
            predicted_prices.append(next_price)
        
        predicted_prices = predicted_prices[1:]  # Remove first (last training price)
        
        # Calculate metrics
        metrics = calculate_metrics(actual_prices, predicted_prices)
        metrics['model_type'] = 'Auto-ARIMA'
        
        return metrics
        
    except Exception as e:
        print(f"ARIMA evaluation error: {e}")
        return {'model_type': 'Auto-ARIMA', 'error': str(e)}

def evaluate_ml_model(model_info: Dict, train_data: pd.DataFrame, 
                     test_data: pd.DataFrame) -> Dict:
    """
    Evaluate ML model performance
    
    Args:
        model_info: Dictionary containing model, scaler, and feature columns
        train_data: Training data
        test_data: Test data
    
    Returns:
        Dictionary with evaluation metrics
    """
    try:
        model = model_info['model']
        scaler = model_info['scaler']
        feature_cols = model_info['feature_cols']
        
        # Prepare test features
        X_test = test_data[feature_cols].fillna(0)
        X_test_scaled = scaler.transform(X_test)
        y_test = test_data['Close'].values
        
        # Make predictions
        predictions = model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, predictions)
        metrics['model_type'] = model_info['model'].__class__.__name__
        
        return metrics
        
    except Exception as e:
        print(f"ML model evaluation error: {e}")
        return {'model_type': 'ML Model', 'error': str(e)}

def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict:
    """
    Calculate common evaluation metrics
    
    Args:
        actual: Actual values
        predicted: Predicted values
    
    Returns:
        Dictionary with evaluation metrics
    """
    if len(actual) != len(predicted):
        return {'error': 'Length mismatch between actual and predicted'}
    
    # Remove any NaN values
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    actual_clean = actual[mask]
    predicted_clean = predicted[mask]
    
    if len(actual_clean) == 0:
        return {'error': 'No valid data for evaluation'}
    
    # Calculate metrics
    mse = np.mean((actual_clean - predicted_clean) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual_clean - predicted_clean))
    
    # Mean absolute percentage error
    mape = np.mean(np.abs((actual_clean - predicted_clean) / actual_clean)) * 100
    
    # R-squared
    ss_res = np.sum((actual_clean - predicted_clean) ** 2)
    ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # Directional accuracy (trend prediction)
    actual_direction = np.diff(actual_clean) > 0
    predicted_direction = np.diff(predicted_clean) > 0
    directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2,
        'directional_accuracy': directional_accuracy,
        'test_samples': len(actual_clean)
    }

def get_evaluation_summary(evaluation_results: Dict) -> pd.DataFrame:
    """
    Create a summary DataFrame of evaluation results
    
    Args:
        evaluation_results: Dictionary with evaluation metrics
    
    Returns:
        DataFrame with evaluation summary
    """
    if not evaluation_results:
        return pd.DataFrame()
    
    summary_data = []
    
    for model_name, metrics in evaluation_results.items():
        if 'error' in metrics:
            summary_data.append({
                'Model': model_name,
                'Type': metrics.get('model_type', 'Unknown'),
                'RMSE': 'Error',
                'MAE': 'Error',
                'MAPE (%)': 'Error',
                'R²': 'Error',
                'Directional Accuracy (%)': 'Error'
            })
        else:
            summary_data.append({
                'Model': model_name,
                'Type': metrics.get('model_type', 'Unknown'),
                'RMSE': f"{metrics.get('rmse', 0):.4f}",
                'MAE': f"{metrics.get('mae', 0):.4f}",
                'MAPE (%)': f"{metrics.get('mape', 0):.2f}",
                'R²': f"{metrics.get('r2', 0):.4f}",
                'Directional Accuracy (%)': f"{metrics.get('directional_accuracy', 0):.2f}"
            })
    
    return pd.DataFrame(summary_data)

def compare_models(evaluation_results: Dict) -> Dict:
    """
    Compare models and rank them by performance
    
    Args:
        evaluation_results: Dictionary with evaluation metrics
    
    Returns:
        Dictionary with model rankings
    """
    if not evaluation_results:
        return {}
    
    # Create comparison data
    comparison = {}
    
    for model_name, metrics in evaluation_results.items():
        if 'error' not in metrics:
            comparison[model_name] = {
                'rmse': metrics.get('rmse', float('inf')),
                'mae': metrics.get('mae', float('inf')),
                'mape': metrics.get('mape', float('inf')),
                'r2': metrics.get('r2', float('-inf')),
                'directional_accuracy': metrics.get('directional_accuracy', 0)
            }
    
    if not comparison:
        return {}
    
    # Rank models by different metrics
    rankings = {}
    
    # RMSE ranking (lower is better)
    rmse_ranking = sorted(comparison.items(), key=lambda x: x[1]['rmse'])
    rankings['rmse'] = [model for model, _ in rmse_ranking]
    
    # MAE ranking (lower is better)
    mae_ranking = sorted(comparison.items(), key=lambda x: x[1]['mae'])
    rankings['mae'] = [model for model, _ in mae_ranking]
    
    # R² ranking (higher is better)
    r2_ranking = sorted(comparison.items(), key=lambda x: x[1]['r2'], reverse=True)
    rankings['r2'] = [model for model, _ in r2_ranking]
    
    # Directional accuracy ranking (higher is better)
    dir_ranking = sorted(comparison.items(), key=lambda x: x[1]['directional_accuracy'], reverse=True)
    rankings['directional_accuracy'] = [model for model, _ in dir_ranking]
    
    return rankings

def align_on_date(left: pd.DataFrame, right: pd.DataFrame, on: str = "Date") -> pd.DataFrame:
    """
    Inner-join on Date; return merged frame.
    
    Args:
        left: Left DataFrame
        right: Right DataFrame
        on: Column name to join on (default: "Date")
    
    Returns:
        Merged DataFrame with inner join on specified column
    """
    if left is None or right is None or left.empty or right.empty:
        return pd.DataFrame()
    
    # Ensure the join column exists in both DataFrames
    if on not in left.columns:
        raise ValueError(f"Column '{on}' not found in left DataFrame")
    if on not in right.columns:
        raise ValueError(f"Column '{on}' not found in right DataFrame")
    
    # Perform inner join
    merged = pd.merge(left, right, on=on, how='inner')
    
    return merged

def mae(y_true, y_pred) -> float:
    """
    Calculate Mean Absolute Error
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Mean Absolute Error as float
    """
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def rmse(y_true, y_pred) -> float:
    """
    Calculate Root Mean Square Error
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Root Mean Square Error as float
    """
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2)))

def mape(y_true, y_pred) -> float:
    """
    Calculate Mean Absolute Percentage Error
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Mean Absolute Percentage Error as float (percentage)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    eps = 1e-9
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)

def compute_backtest_errors(actual_df: pd.DataFrame, rf_df: pd.DataFrame, 
                           prophet_df: pd.DataFrame) -> dict:
    """
    Compute backtest errors for Random Forest and Prophet models
    
    Args:
        actual_df: DataFrame with actual values (Date, Close columns)
        rf_df: DataFrame with Random Forest predictions (Date, rf_pred columns)
        prophet_df: DataFrame with Prophet predictions (Date, prophet_pred columns)
    
    Returns:
        Dictionary with MAE/RMSE/MAPE per model
    """
    if actual_df is None or actual_df.empty:
        return {'error': 'Actual data is empty or None'}
    
    results = {}
    
    # Validate required columns
    required_actual = ['Date', 'Close']
    if not all(col in actual_df.columns for col in required_actual):
        return {'error': 'Actual data missing required columns: Date, Close'}
    
    # Process Random Forest predictions
    if rf_df is not None and not rf_df.empty and 'rf_pred' in rf_df.columns:
        try:
            # Align RF predictions with actual data
            rf_aligned = align_on_date(actual_df, rf_df, on='Date')
            
            if not rf_aligned.empty:
                y_true_rf = rf_aligned['Close'].values
                y_pred_rf = rf_aligned['rf_pred'].values
                
                # Remove any NaN values
                mask_rf = ~(np.isnan(y_true_rf) | np.isnan(y_pred_rf))
                y_true_clean_rf = y_true_rf[mask_rf]
                y_pred_clean_rf = y_pred_rf[mask_rf]
                
                if len(y_true_clean_rf) > 0:
                    results['random_forest'] = {
                        'mae': mae(y_true_clean_rf, y_pred_clean_rf),
                        'rmse': rmse(y_true_clean_rf, y_pred_clean_rf),
                        'mape': mape(y_true_clean_rf, y_pred_clean_rf),
                        'samples': len(y_true_clean_rf)
                    }
                else:
                    results['random_forest'] = {'error': 'No valid data after alignment'}
            else:
                results['random_forest'] = {'error': 'No overlapping dates with actual data'}
        except Exception as e:
            results['random_forest'] = {'error': f'RF evaluation failed: {str(e)}'}
    else:
        results['random_forest'] = {'error': 'RF predictions not available or missing rf_pred column'}
    
    # Process Prophet predictions
    if prophet_df is not None and not prophet_df.empty and 'prophet_pred' in prophet_df.columns:
        try:
            # Align Prophet predictions with actual data
            prophet_aligned = align_on_date(actual_df, prophet_df, on='Date')
            
            if not prophet_aligned.empty:
                y_true_prophet = prophet_aligned['Close'].values
                y_pred_prophet = prophet_aligned['prophet_pred'].values
                
                # Remove any NaN values
                mask_prophet = ~(np.isnan(y_true_prophet) | np.isnan(y_pred_prophet))
                y_true_clean_prophet = y_true_prophet[mask_prophet]
                y_pred_clean_prophet = y_pred_prophet[mask_prophet]
                
                if len(y_true_clean_prophet) > 0:
                    results['prophet'] = {
                        'mae': mae(y_true_clean_prophet, y_pred_clean_prophet),
                        'rmse': rmse(y_true_clean_prophet, y_pred_clean_prophet),
                        'mape': mape(y_true_clean_prophet, y_pred_clean_prophet),
                        'samples': len(y_true_clean_prophet)
                    }
                else:
                    results['prophet'] = {'error': 'No valid data after alignment'}
            else:
                results['prophet'] = {'error': 'No overlapping dates with actual data'}
        except Exception as e:
            results['prophet'] = {'error': f'Prophet evaluation failed: {str(e)}'}
    else:
        results['prophet'] = {'error': 'Prophet predictions not available or missing prophet_pred column'}
    
    # Add summary statistics
    if 'random_forest' in results and 'error' not in results['random_forest']:
        results['summary'] = {
            'total_samples': results['random_forest']['samples'],
            'models_evaluated': len([k for k in results.keys() if k != 'summary' and 'error' not in results[k]])
        }
    
    return results
