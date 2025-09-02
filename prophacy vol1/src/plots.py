"""
Plotting utilities for Stock Forecast AI
Creates visualizations for stock data, predictions, and model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('default')

# --- BEGIN PATCH ---
def _finite_concat(*arrays) -> np.ndarray:
    vals = []
    for a in arrays:
        if a is None:
            continue
        if isinstance(a, (pd.Series, pd.DataFrame)):
            a = a.values.ravel()
        arr = np.asarray(a, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            vals.append(arr)
    return np.concatenate(vals) if vals else np.array([])
# --- END PATCH ---

def _to_rupees(series: pd.Series) -> pd.Series:
    """Return series on rupee scale. If it looks like a log series (max<50 and min>0), exponentiate."""
    if series is None:
        return series
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return series
    s2 = series.copy()
    # Heuristic: typical ln(price) ~ 3..9; raw rupees are >> 50 for NSE largecaps
    if s.max() < 50 and s.min() > 0:
        s2 = np.exp(pd.to_numeric(series, errors="coerce"))
    else:
        s2 = pd.to_numeric(series, errors="coerce")
    return s2

def _clean_limits(*arrays):
    vals = []
    for a in arrays:
        if a is None:
            continue
        v = pd.to_numeric(pd.Series(a), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if not v.empty:
            vals.append(v)
    if not vals:
        return None, None
    allv = pd.concat(vals)
    return float(allv.min()), float(allv.max())

def plot_predictions(historical_data: pd.DataFrame, 
                    forecast_data: pd.DataFrame, 
                    symbol: str = "STOCK") -> None:
    """
    Plot historical data with forecast predictions
    
    Args:
        historical_data: DataFrame with historical stock data
        forecast_data: DataFrame with forecast predictions
        symbol: Stock symbol for title
    """
    if historical_data is None or historical_data.empty:
        st.warning("No historical data to plot")
        return
    
    if forecast_data is None or forecast_data.empty:
        st.warning("No forecast data to plot")
        return
    
    try:
        # Create the plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot historical data
        ax.plot(historical_data['Date'], historical_data['Close'], 
                label='Historical', color='blue', linewidth=2)
        
        # Plot forecast
        ax.plot(forecast_data['Date'], forecast_data['Close'], 
                label='Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals if available
        if 'Lower' in forecast_data.columns and 'Upper' in forecast_data.columns:
            ax.fill_between(forecast_data['Date'], 
                           forecast_data['Lower'], 
                           forecast_data['Upper'], 
                           alpha=0.3, color='red', label='Confidence Interval')
        
        # Customize the plot
        ax.set_title(f'{symbol} Stock Price Forecast', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45)
        
        # Adjust layout
        plt.tight_layout()
        
        # Display in Streamlit
        st.pyplot(fig)
        plt.close(fig)
        
    except Exception as e:
        st.error(f"Error creating prediction plot: {e}")

def plot_evaluation(evaluation_results: Dict) -> None:
    """
    Plot model evaluation results
    
    Args:
        evaluation_results: Dictionary with evaluation metrics for each model
    """
    if not evaluation_results:
        st.warning("No evaluation results to plot")
        return
    
    try:
        # Create comparison plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Extract model names and metrics
        model_names = list(evaluation_results.keys())
        metrics = ['rmse', 'mae', 'r2', 'directional_accuracy']
        metric_labels = ['RMSE', 'MAE', 'R²', 'Directional Accuracy (%)']
        
        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[i // 2, i % 2]
            
            # Get values for this metric
            values = []
            valid_models = []
            
            for model_name in model_names:
                if 'error' not in evaluation_results[model_name]:
                    values.append(evaluation_results[model_name].get(metric, 0))
                    valid_models.append(model_name)
            
            if values:
                # Create bar plot
                bars = ax.bar(valid_models, values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
                ax.set_title(f'{label} Comparison')
                ax.set_ylabel(label)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.3f}', ha='center', va='bottom')
                
                # Rotate x-axis labels
                ax.tick_params(axis='x', rotation=45)
        
        # Adjust layout
        plt.tight_layout()
        
        # Display in Streamlit
        st.pyplot(fig)
        plt.close(fig)
        
    except Exception as e:
        st.error(f"Error creating evaluation plot: {e}")

def plot_technical_indicators(data: pd.DataFrame, symbol: str = "STOCK") -> None:
    """
    Plot technical indicators for stock analysis
    
    Args:
        data: DataFrame with technical indicators
        symbol: Stock symbol for title
    """
    if data is None or data.empty:
        st.warning("No data to plot")
        return
    
    try:
        # Create subplots for different indicators
        fig, axes = plt.subplots(4, 1, figsize=(12, 12))
        fig.suptitle(f'{symbol} Technical Analysis', fontsize=16, fontweight='bold')
        
        # Price and moving averages
        axes[0].plot(data['Date'], data['Close'], label='Close Price', color='blue', linewidth=2)
        if 'SMA_20' in data.columns:
            axes[0].plot(data['Date'], data['SMA_20'], label='SMA 20', color='red', alpha=0.7)
        if 'SMA_50' in data.columns:
            axes[0].plot(data['Date'], data['SMA_50'], label='SMA 50', color='green', alpha=0.7)
        axes[0].set_title('Price and Moving Averages')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # RSI
        if 'RSI' in data.columns:
            axes[1].plot(data['Date'], data['RSI'], label='RSI', color='purple', linewidth=2)
            axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
            axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
            axes[1].set_title('Relative Strength Index (RSI)')
            axes[1].set_ylabel('RSI')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # MACD
        if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
            axes[2].plot(data['Date'], data['MACD'], label='MACD', color='blue', linewidth=2)
            axes[2].plot(data['Date'], data['MACD_Signal'], label='Signal', color='red', linewidth=2)
            axes[2].bar(data['Date'], data['MACD_Histogram'], label='Histogram', alpha=0.5, color='gray')
            axes[2].set_title('MACD')
            axes[2].set_ylabel('MACD')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        
        # Volume
        if 'Volume' in data.columns:
            axes[3].bar(data['Date'], data['Volume'], alpha=0.7, color='orange', label='Volume')
            if 'Volume_SMA' in data.columns:
                axes[3].plot(data['Date'], data['Volume_SMA'], label='Volume SMA', color='red', linewidth=2)
            axes[3].set_title('Volume')
            axes[3].set_ylabel('Volume')
            axes[3].legend()
            axes[3].grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        for ax in axes:
            ax.tick_params(axis='x', rotation=45)
        
        # Adjust layout
        plt.tight_layout()
        
        # Display in Streamlit
        st.pyplot(fig)
        plt.close(fig)
        
    except Exception as e:
        st.error(f"Error creating technical indicators plot: {e}")

def plot_model_predictions_comparison(predictions: Dict, 
                                    historical_data: pd.DataFrame,
                                    symbol: str = "STOCK") -> None:
    """
    Plot predictions from all models for comparison
    
    Args:
        predictions: Dictionary with predictions from different models
        historical_data: DataFrame with historical data
        symbol: Stock symbol for title
    """
    if not predictions or historical_data is None or historical_data.empty:
        st.warning("No data to plot")
        return
    
    try:
        # Create the plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Plot historical data
        ax.plot(historical_data['Date'], historical_data['Close'], 
                label='Historical', color='black', linewidth=3, alpha=0.8)
        
        # Plot predictions from each model
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, (model_name, pred_df) in enumerate(predictions.items()):
            if pred_df is not None and not pred_df.empty:
                color = colors[i % len(colors)]
                ax.plot(pred_df['Date'], pred_df['Close'], 
                       label=f'{model_name.title()}', 
                       color=color, linewidth=2, linestyle='--')
        
        # Customize the plot
        ax.set_title(f'{symbol} Model Predictions Comparison', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45)
        
        # Adjust layout
        plt.tight_layout()
        
        # Display in Streamlit
        st.pyplot(fig)
        plt.close(fig)
        
    except Exception as e:
        st.error(f"Error creating model comparison plot: {e}")

def create_summary_statistics(data: pd.DataFrame, 
                            forecast_data: pd.DataFrame) -> None:
    """
    Display summary statistics for the data and forecast
    
    Args:
        data: Historical data DataFrame
        forecast_data: Forecast data DataFrame
    """
    if data is None or data.empty:
        st.warning("No historical data available")
        return
    
    # Historical data statistics
    st.subheader("📊 Historical Data Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Data Points", len(data))
        st.metric("Start Date", data['Date'].min().strftime('%Y-%m-%d'))
        st.metric("End Date", data['Date'].max().strftime('%Y-%m-%d'))
    
    with col2:
        st.metric("Min Price", f"${data['Close'].min():.2f}")
        st.metric("Max Price", f"${data['Close'].max():.2f}")
        st.metric("Current Price", f"${data['Close'].iloc[-1]:.2f}")
    
    with col3:
        st.metric("Mean Price", f"${data['Close'].mean():.2f}")
        st.metric("Std Dev", f"${data['Close'].std():.2f}")
        st.metric("Total Return", f"{((data['Close'].iloc[-1] / data['Close'].iloc[0] - 1) * 100):.2f}%")
    
    # Forecast statistics
    if forecast_data is not None and not forecast_data.empty:
        st.subheader("🔮 Forecast Statistics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Forecast Days", len(forecast_data))
            st.metric("Forecast Start", forecast_data['Date'].min().strftime('%Y-%m-%d'))
            st.metric("Forecast End", forecast_data['Date'].max().strftime('%Y-%m-%d'))
        
        with col2:
            st.metric("Forecast Start Price", f"${forecast_data['Close'].iloc[0]:.2f}")
            st.metric("Forecast End Price", f"${forecast_data['Close'].iloc[-1]:.2f}")
            st.metric("Total Change", f"${forecast_data['Close'].iloc[-1] - forecast_data['Close'].iloc[0]:.2f}")
        
        with col3:
            total_change_pct = ((forecast_data['Close'].iloc[-1] / forecast_data['Close'].iloc[0] - 1) * 100)
            st.metric("Total Change %", f"{total_change_pct:.2f}%")
            st.metric("Daily Avg Change", f"${np.mean(np.diff(forecast_data['Close'])):.2f}")
            st.metric("Trend", "📈 Up" if total_change_pct > 0 else "📉 Down")

def plot_backtest(
    symbol: str,
    historical: Optional[pd.Series],
    actual: pd.Series,
    rf: Optional[pd.Series] = None,
    prophet: Optional[pd.Series] = None,
    blend: Optional[pd.Series] = None,
    lower: Optional[pd.Series] = None,
    upper: Optional[pd.Series] = None,
):
    fig, ax = plt.subplots(figsize=(14, 8))

    # --- FIX PREDICTION DATES ---
    # Ensure predictions align with actual dates
    def _align_prediction_dates(pred_series, actual_series, series_name):
        if pred_series is None or len(pred_series) == 0:
            return pred_series
        
        # If the prediction series doesn't have a proper datetime index, create one
        if not isinstance(pred_series.index, pd.DatetimeIndex):
            # Create future dates starting from the last date of actual data
            last_date = actual_series.index[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                       periods=len(pred_series),
                                       freq='B')  # Business days
            # Create a new series with proper dates
            aligned_series = pd.Series(pred_series.values, index=future_dates)
            print(f"⚠️ {series_name} dates aligned: {len(future_dates)} periods from {last_date}")
            return aligned_series
        
        return pred_series
    
    # Align all prediction series
    rf = _align_prediction_dates(rf, actual, "Random Forest")
    prophet = _align_prediction_dates(prophet, actual, "Prophet")
    blend = _align_prediction_dates(blend, actual, "Blended")
    lower = _align_prediction_dates(lower, actual, "Lower bound")
    upper = _align_prediction_dates(upper, actual, "Upper bound")

    # Create unified predictions DataFrame for perfect x-axis alignment
    predictions_df = pd.DataFrame(index=actual.index)
    if rf is not None and len(rf) > 0:
        predictions_df['RandomForest'] = rf.reindex(actual.index)
    if prophet is not None and len(prophet) > 0:
        predictions_df['Prophet'] = prophet.reindex(actual.index)
    if blend is not None and len(blend) > 0:
        predictions_df['Blended'] = blend.reindex(actual.index)

    if historical is not None and len(historical) > 0:
        ax.plot(historical.index, historical.values, ls="--", color="0.6", label="Historical (≤2019)")

    ax.plot(actual.index, actual.values, color="black", lw=2.2, label="Actual (2020–2025)")

    # Plot predictions with aligned x-axis
    if 'RandomForest' in predictions_df.columns:
        ax.plot(predictions_df.index, predictions_df['RandomForest'], label="Random Forest", linestyle=":", color="blue", linewidth=1.8)
    if 'Prophet' in predictions_df.columns:
        ax.plot(predictions_df.index, predictions_df['Prophet'], label="Prophet", linestyle=":", color="orange", linewidth=1.8)
    if 'Blended' in predictions_df.columns:
        print("Predictions head:\n", predictions_df.head())
        print("Predictions tail:\n", predictions_df.tail())
        print("Predictions index range:", predictions_df.index.min(), "→", predictions_df.index.max())
        print("Actual index range:", actual.index.min(), "→", actual.index.max())
        ax.plot(predictions_df.index, predictions_df['Blended'], label="Blended Prediction", linestyle="--", color="red", linewidth=2.2)

    if lower is not None and upper is not None:
        common = lower.index.intersection(upper.index)
        if len(common) > 0:
            ax.fill_between(common, lower.loc[common].values, upper.loc[common].values,
                            color="red", alpha=0.15, label="Uncertainty Band")

    # Y-limits from all finite values
    y = _finite_concat(historical, actual, rf, prophet, blend, lower, upper)
    if y.size:
        pad = max(1.0, 0.1 * (y.max() - y.min()))
        ax.set_ylim(y.min() - pad, y.max() + pad)

    ax.set_title(f"Backtest Results - Tata Motors ({symbol})", fontsize=18, pad=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Stock Price (₹)", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fancybox=True)

    return fig


def debug_data_info(df: pd.DataFrame, name: str) -> None:
    """
    Debug function to print detailed information about a DataFrame.
    
    Args:
        df: DataFrame to debug
        name: Name identifier for the DataFrame
    """
    print(f"\n=== DEBUG: {name} ===")
    if df is None:
        print("DataFrame is None")
        return
    
    if df.empty:
        print("DataFrame is empty")
        return
    
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Data types: {df.dtypes.to_dict()}")
    
    if 'Date' in df.columns:
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    if 'Close' in df.columns:
        print(f"Close range: {df['Close'].min():.2f} to {df['Close'].max():.2f}")
        print(f"Close sample: {df['Close'].head(5).tolist()}")
    
    # Check for any prediction columns
    pred_cols = [col for col in df.columns if 'pred' in col.lower()]
    if pred_cols:
        for col in pred_cols:
            print(f"{col} range: {df[col].min():.2f} to {df[col].max():.2f}")
    
    print(f"First few rows:")
    print(df.head(3))
    print("=" * 50)

def plot_forecast(
    symbol: str,
    past: pd.Series,                  # actuals through 2025-12-31
    rf_fc: Optional[pd.Series] = None,
    prophet_fc: Optional[pd.Series] = None,
    blend_fc: Optional[pd.Series] = None,
    lower_fc: Optional[pd.Series] = None,
    upper_fc: Optional[pd.Series] = None,
    forecast_start=None,
):
    fig, ax = plt.subplots(figsize=(14, 8))

    # --- FIX PREDICTION DATES ---
    # Ensure predictions align with past dates
    def _align_forecast_dates(pred_series, past_series, series_name):
        if pred_series is None or len(pred_series) == 0:
            return pred_series
        
        # If the prediction series doesn't have a proper datetime index, create one
        if not isinstance(pred_series.index, pd.DatetimeIndex):
            # Create future dates starting from the last date of past data
            last_date = past_series.index[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                       periods=len(pred_series),
                                       freq='B')  # Business days
            # Create a new series with proper dates
            aligned_series = pd.Series(pred_series.values, index=future_dates)
            print(f"⚠️ {series_name} dates aligned: {len(future_dates)} periods from {last_date}")
            return aligned_series
        
        return pred_series
    
    # Align all forecast series
    rf_fc = _align_forecast_dates(rf_fc, past, "Random Forest Forecast")
    prophet_fc = _align_forecast_dates(prophet_fc, past, "Prophet Forecast")
    blend_fc = _align_forecast_dates(blend_fc, past, "Blended Forecast")
    lower_fc = _align_forecast_dates(lower_fc, past, "Lower bound")
    upper_fc = _align_forecast_dates(upper_fc, past, "Upper bound")

    # Create unified forecast DataFrame for perfect x-axis alignment
    # For forecasts, we need to create a continuous date range from past to future
    forecast_df = pd.DataFrame()  # Initialize empty DataFrame
    if any([rf_fc is not None, prophet_fc is not None, blend_fc is not None]):
        # Get the last date from past data
        last_past_date = past.index[-1]
        
        # Find the longest forecast series to determine the date range
        max_forecast_length = 0
        if rf_fc is not None and len(rf_fc) > 0:
            max_forecast_length = max(max_forecast_length, len(rf_fc))
        if prophet_fc is not None and len(prophet_fc) > 0:
            max_forecast_length = max(max_forecast_length, len(prophet_fc))
        if blend_fc is not None and len(blend_fc) > 0:
            max_forecast_length = max(max_forecast_length, len(blend_fc))
        
        if max_forecast_length > 0:
            # Create future dates starting from the day after the last past date
            future_dates = pd.date_range(start=last_past_date + pd.Timedelta(days=1),
                                       periods=max_forecast_length,
                                       freq='B')  # Business days
            
            # Create forecast DataFrame
            forecast_df = pd.DataFrame(index=future_dates)
            if rf_fc is not None and len(rf_fc) > 0:
                forecast_df['RandomForest'] = rf_fc.reindex(future_dates)
            if prophet_fc is not None and len(prophet_fc) > 0:
                forecast_df['Prophet'] = prophet_fc.reindex(future_dates)
            if blend_fc is not None and len(blend_fc) > 0:
                forecast_df['Blended'] = blend_fc.reindex(future_dates)

    ax.plot(past.index, past.values, color="black", lw=2.2, label="Actual (≤2025)")

    # Plot forecasts with aligned x-axis
    if 'RandomForest' in forecast_df.columns:
        ax.plot(forecast_df.index, forecast_df['RandomForest'], label="Random Forest Forecast", linestyle=":", color="blue", linewidth=1.8)
    if 'Prophet' in forecast_df.columns:
        ax.plot(forecast_df.index, forecast_df['Prophet'], label="Prophet Forecast", linestyle=":", color="orange", linewidth=1.8)
    if 'Blended' in forecast_df.columns:
        ax.plot(forecast_df.index, forecast_df['Blended'], label="Blended Forecast", linestyle="--", color="red", linewidth=2.2)

    if lower_fc is not None and upper_fc is not None:
        common = lower_fc.index.intersection(upper_fc.index)
        if len(common) > 0:
            ax.fill_between(common, lower_fc.loc[common].values, upper_fc.loc[common].values,
                            color="red", alpha=0.15, label="Uncertainty Band")

    if forecast_start is not None:
        ax.axvline(pd.to_datetime(forecast_start), color="0.4", lw=1.5, ls="--")

    y = _finite_concat(past, rf_fc, prophet_fc, blend_fc, lower_fc, upper_fc)
    if y.size:
        pad = max(1.0, 0.1 * (y.max() - y.min()))
        ax.set_ylim(y.min() - pad, y.max() + pad)

    ax.set_title(f"Future Forecast - Tata Motors ({symbol})", fontsize=18, pad=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Stock Price (₹)", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fancybox=True)

    return fig
