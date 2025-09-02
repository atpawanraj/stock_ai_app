"""
Stock Forecast AI - Main Streamlit Application
A comprehensive stock price prediction system using multiple models
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
from streamlit.runtime.caching import cache_resource
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Forecast AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #155724;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">📈 Stock Forecast AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced stock price prediction using Random Forest, Prophet, and Auto-ARIMA models</p>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This application is for educational and research purposes only. 
    Stock predictions are inherently uncertain and should not be used as the sole basis for investment decisions. 
    Always conduct thorough research, consult financial advisors, and understand market risks.
</div>
""", unsafe_allow_html=True)

# Cache information
st.markdown("""
<div style="background-color: #e8f4fd; border: 1px solid #bee5eb; border-radius: 5px; padding: 1rem; margin: 1rem 0; font-size: 0.9rem; color: #0c5460;">
    💡 <strong>Performance Tip:</strong> Models are automatically cached after first training. 
    Subsequent runs (backtests/forecasts) will be instant as they reuse cached models. 
    Clear cache only if you want to retrain models or encounter issues.
</div>
""", unsafe_allow_html=True)

# Helper function to ensure data is in rupees
def _ensure_rupees(series):
    """Ensure series is in rupees (not log space) before plotting"""
    import numpy as np
    import pandas as pd
    
    if series is None:
        return series
    
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if s.max() <= 15 and s.median() <= 10:
        return np.exp(s)
    return s

# Import required modules
@st.cache_resource
def import_modules():
    """Import required modules with error handling"""
    try:
        from src.data_utils import TICKER_MAP, load_prices_csv, slice_date, load_stock_csv, split_historical_actual, to_series_aligned, is_log_space
        from src.features import add_historical_features
        from src.models import train_rf_on_cutoff, train_trend_on_cutoff
        from src.evals import compute_backtest_errors
        from src.blend import inverse_error_weights, make_blend_frame
        from src.plots import plot_backtest, plot_forecast
        
        return {
            'TICKER_MAP': TICKER_MAP,
            'load_prices_csv': load_prices_csv,
            'slice_date': slice_date,
            'load_stock_csv': load_stock_csv,
            'split_historical_actual': split_historical_actual,
            'to_series_aligned': to_series_aligned,
            'is_log_space': is_log_space,
            'add_historical_features': add_historical_features,
            'train_rf_on_cutoff': train_rf_on_cutoff,
            'train_trend_on_cutoff': train_trend_on_cutoff,
            'compute_backtest_errors': compute_backtest_errors,
            'inverse_error_weights': inverse_error_weights,
            'make_blend_frame': make_blend_frame,
            'plot_backtest': plot_backtest,
            'plot_forecast': plot_forecast
        }
    except ImportError as e:
        st.error(f"Error importing required modules: {e}")
        st.error("Please ensure all dependencies are installed and the src/ directory is properly set up.")
        return None

# Load modules
modules = import_modules()
if modules is None:
    st.stop()

# Sidebar configuration
st.sidebar.title("🎯 Configuration")

# Company selection
selected_company = st.sidebar.selectbox(
    "Select Company:",
    options=list(modules['TICKER_MAP'].keys()),
    index=0,
    help="Choose a company from the dropdown to analyze"
)

# Get ticker symbol
ticker_symbol = modules['TICKER_MAP'][selected_company]

# Action buttons
st.sidebar.markdown("---")
st.sidebar.markdown("### 🚀 Actions")

run_backtest = st.sidebar.button(
    "Run Backtest (2020–2025)",
    type="primary",
    help="Run backtest analysis on historical data from 2020-2025"
)

run_forecast = st.sidebar.button(
    "Run Forecast (2026–2030)",
    type="secondary",
    help="Generate future forecasts for 2026-2030"
)

# Data loading with caching
@st.cache_data
def load_ticker_data(ticker: str) -> pd.DataFrame:
    """Load CSV data for selected ticker with caching"""
    try:
        data = modules['load_prices_csv'](ticker)
        st.success(f"✅ Successfully loaded {len(data)} records for {ticker}")
        return data
    except FileNotFoundError as e:
        st.error(f"❌ Data file not found for {ticker}")
        st.error(f"Error: {e}")
        return None
    except Exception as e:
        st.error(f"❌ Error loading data for {ticker}: {e}")
        return None

# Feature computation with caching
@st.cache_data
def compute_historical_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute historical features with caching"""
    try:
        features = modules['add_historical_features'](data)
        st.success(f"✅ Successfully computed features for {len(features)} records")
        return features
    except Exception as e:
        st.error(f"❌ Error computing features: {e}")
        return None

# Model training with caching
@cache_resource
def train_models_on_cutoff(features_df: pd.DataFrame, cutoff: str, ticker_symbol: str):
    """
    Train models on data up to cutoff date with caching.
    
    Args:
        features_df: DataFrame with computed features
        cutoff: Training cutoff date (YYYY-MM-DD)
        ticker_symbol: Stock ticker symbol for cache key differentiation
    
    Returns:
        Tuple of (rf_model, trend_model) or (None, None) if training fails
    """
    try:
        # Create a unique cache key based on data hash and cutoff
        data_hash = hash(features_df.to_string())
        cache_key = f"{ticker_symbol}_{cutoff}_{data_hash}"
        
        # Train Random Forest model
        rf_model = modules['train_rf_on_cutoff'](features_df, cutoff)
        
        # Train Trend model (Prophet or Auto-ARIMA)
        trend_model = modules['train_trend_on_cutoff'](features_df, cutoff)
        
        if rf_model is not None and trend_model is not None:
            print(f"✅ Models trained successfully for {ticker_symbol} up to {cutoff}")
            return rf_model, trend_model
        else:
            print(f"❌ Model training failed for {ticker_symbol}")
            return None, None
            
    except Exception as e:
        print(f"❌ Error training models for {ticker_symbol}: {e}")
        return None, None

# Main application logic
def main():
    """Main application function"""
    
    # Display selected company info
    st.markdown(f"### 📊 Analyzing: {selected_company} ({ticker_symbol})")
    
    # Load data if not already loaded
    if 'full_data' not in st.session_state:
        with st.spinner("Loading data..."):
            st.session_state.full_data = load_ticker_data(ticker_symbol)
    
    if st.session_state.full_data is None:
        st.error("Cannot proceed without data. Please check the data directory.")
        return
    
    # Compute features if not already computed
    if 'features_data' not in st.session_state:
        with st.spinner("Computing historical features..."):
            st.session_state.features_data = compute_historical_features(st.session_state.full_data)
    
    if st.session_state.features_data is None:
        st.error("Cannot proceed without features. Please check the data.")
        return
    
    # Display data summary
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(st.session_state.full_data))
    with col2:
        st.metric("Date Range", f"{st.session_state.full_data['Date'].min().strftime('%Y-%m-%d')} to {st.session_state.full_data['Date'].max().strftime('%Y-%m-%d')}")
    with col3:
        st.metric("Current Price", f"${st.session_state.full_data['Close'].iloc[-1]:.2f}")
    
    # Backtest workflow
    if run_backtest:
        st.markdown("---")
        st.markdown("## 🔍 Running Backtest (2020-2025)")
        
        try:
            # Define time periods
            train_cutoff = '2019-12-31'
            backtest_start = '2020-01-01'
            backtest_end = '2025-12-31'
            
            st.info(f"📅 Training cutoff: {train_cutoff}")
            st.info(f"📅 Backtest window: {backtest_start} to {backtest_end}")
            
            # Train models
            if 'rf_model' not in st.session_state or 'trend_model' not in st.session_state:
                with st.spinner("Training models (this may take a few minutes on first run)..."):
                    rf_model, trend_model = train_models_on_cutoff(
                        st.session_state.features_data, 
                        train_cutoff, 
                        ticker_symbol
                    )
                if rf_model is not None and trend_model is not None:
                    st.session_state.rf_model = rf_model
                    st.session_state.trend_model = trend_model
                    st.success("✅ Models trained and cached successfully!")
                else:
                    st.error("Model training failed. Cannot proceed with backtest.")
                    return
            else:
                rf_model = st.session_state.rf_model
                trend_model = st.session_state.trend_model
                st.success("✅ Using cached models (no retraining needed)")
            
            # Split data for backtest
            with st.spinner("Preparing backtest data..."):
                # Historical data (≤2019)
                hist_data = st.session_state.full_data[st.session_state.full_data["Date"] < "2020-01-01"]
                
                # Actual data (2020-2025)
                actual_data = st.session_state.full_data[(st.session_state.full_data["Date"] >= "2020-01-01") & (st.session_state.full_data["Date"] <= "2025-12-31")]
                
                # Features for backtest period
                backtest_features = modules['slice_date'](st.session_state.features_data, backtest_start, backtest_end)
            
            # Generate predictions
            with st.spinner("Generating backtest predictions..."):
                # Random Forest predictions
                rf_predictions = rf_model.predict_recursive(backtest_features, backtest_start, backtest_end)
                
                # Trend model predictions
                trend_predictions = trend_model.predict_range(backtest_start, backtest_end, backtest_features)
            
            # Create blended predictions
            with st.spinner("Creating blended predictions..."):
                # Get prediction column names based on model type
                if hasattr(trend_model, 'model_type') and trend_model.model_type == 'prophet':
                    prophet_col = 'prophet_pred'
                else:
                    prophet_col = 'arima_pred'
                
                # Prepare DataFrames for blending
                rf_df = rf_predictions[['Date', 'rf_pred']]
                prophet_df = trend_predictions[['Date', prophet_col]].rename(columns={prophet_col: 'prophet_pred'})
                
                # Calculate weights based on performance (placeholder - would need actual MAE values)
                w_rf, w_prophet = 0.5, 0.5  # Equal weights for now
                
                # Create blend frame
                blend_df = modules['make_blend_frame'](rf_df, prophet_df, w_rf, w_prophet)
            
            # Compute backtest errors
            with st.spinner("Computing backtest errors..."):
                backtest_errors = modules['compute_backtest_errors'](actual_data, rf_df, prophet_df)
            


            
            # --- BEGIN PATCH ---
            # Load full data once (rupees)
            df_all = modules['load_stock_csv'](ticker_symbol, data_dir="data")
            historical, actual = modules['split_historical_actual'](df_all)

            # Safety: stop if Close is in log space
            if modules['is_log_space'](actual):
                st.error("Your 'Close' looks log-transformed (values ~ 3–10). Ensure you plot raw rupee prices.")
                st.stop()

            # ====== Get model backtest predictions aligned to ACTUAL dates (2020–2025) ======
            # Extract predictions from model outputs and align to actual dates
            rf_back = modules['to_series_aligned'](rf_df['rf_pred'], actual.index)
            pr_back = modules['to_series_aligned'](prophet_df['prophet_pred'], actual.index)
            blend_back = modules['to_series_aligned'](blend_df['blend_pred'], actual.index)
            
            # Extract uncertainty bounds if available
            pr_lower_back = None
            pr_upper_back = None
            if 'min_pred' in blend_df.columns and 'max_pred' in blend_df.columns:
                pr_lower_back = modules['to_series_aligned'](blend_df['min_pred'], actual.index)
                pr_upper_back = modules['to_series_aligned'](blend_df['max_pred'], actual.index)
            
            # Ensure all predictions are in rupees before plotting
            rf_back = _ensure_rupees(rf_back)
            pr_back = _ensure_rupees(pr_back)
            blend_back = _ensure_rupees(blend_back)
            pr_lower_back = _ensure_rupees(pr_lower_back)
            pr_upper_back = _ensure_rupees(pr_upper_back)

            st.subheader("📉 Backtest Visualization")
            backtest_fig = modules['plot_backtest'](
                symbol=ticker_symbol,
                historical=historical,
                actual=actual,
                rf=rf_back,
                prophet=pr_back,
                blend=blend_back,
                lower=pr_lower_back,
                upper=pr_upper_back,
            )
            st.pyplot(backtest_fig, use_container_width=True)
            # --- END PATCH ---
            
            # Store results for potential reuse
            st.session_state.backtest_results = {
                'rf_predictions': rf_df,
                'prophet_predictions': prophet_df,
                'blend_predictions': blend_df,
                'errors': backtest_errors
            }
            
            st.success("✅ Backtest completed successfully!")
            
        except Exception as e:
            st.error(f"❌ Backtest failed: {e}")
            st.exception(e)
    
    # Forecast workflow
    if run_forecast:
        st.markdown("---")
        st.markdown("## 🔮 Running Forecast (2026-2030)")
        
        try:
            # Check if we have trained models
            if 'rf_model' not in st.session_state or 'trend_model' not in st.session_state:
                st.warning("⚠️ Please run backtest first to train models.")
                return
            
            # Define forecast period
            forecast_start = '2026-01-01'
            forecast_end = '2030-12-31'
            
            st.info(f"📅 Forecast period: {forecast_start} to {forecast_end}")
            
            # Generate future predictions
            with st.spinner("Generating future predictions..."):
                # Random Forest predictions
                rf_future = st.session_state.rf_model.predict_recursive(
                    st.session_state.features_data, forecast_start, forecast_end
                )
                
                # Trend model predictions
                trend_future = st.session_state.trend_model.predict_range(forecast_start, forecast_end, st.session_state.features_data)
            
            # Create blended future predictions
            with st.spinner("Creating blended future predictions..."):
                # Get prediction column names
                if hasattr(st.session_state.trend_model, 'model_type') and st.session_state.trend_model.model_type == 'prophet':
                    prophet_col = 'prophet_pred'
                else:
                    prophet_col = 'arima_pred'
                
                # Prepare DataFrames for blending
                rf_future_df = rf_future[['Date', 'rf_pred']]
                prophet_future_df = trend_future[['Date', prophet_col]].rename(columns={prophet_col: 'prophet_pred'})
                
                # Use equal weights for future forecast (or could use backtest performance)
                w_rf, w_prophet = 0.5, 0.5
                
                # Create blend frame
                blend_future_df = modules['make_blend_frame'](rf_future_df, prophet_future_df, w_rf, w_prophet)
            

            # --- BEGIN PATCH ---
            # Past actuals through 2025-12-31 (rupees)
            past = df_all["Close"].loc[: "2025-12-31"].astype(float)

            # ====== Get model forecast predictions for 2026–2030 (align to their own date index) ======
            # Extract predictions from model outputs and align to their own date index
            rf_fc = modules['to_series_aligned'](rf_future_df['rf_pred'], None)
            pr_fc = modules['to_series_aligned'](prophet_future_df['prophet_pred'], None)
            blend_fc = modules['to_series_aligned'](blend_future_df['blend_pred'], None)
            
            # Extract uncertainty bounds if available
            pr_lower_fc = None
            pr_upper_fc = None
            if 'min_pred' in blend_future_df.columns and 'max_pred' in blend_future_df.columns:
                pr_lower_fc = modules['to_series_aligned'](blend_future_df['min_pred'], None)
                pr_upper_fc = modules['to_series_aligned'](blend_future_df['max_pred'], None)
            
            # Ensure all predictions are in rupees before plotting
            rf_fc = _ensure_rupees(rf_fc)
            pr_fc = _ensure_rupees(pr_fc)
            blend_fc = _ensure_rupees(blend_fc)
            pr_lower_fc = _ensure_rupees(pr_lower_fc)
            pr_upper_fc = _ensure_rupees(pr_upper_fc)

            st.subheader("📈 Forecast Visualization")
            forecast_fig = modules['plot_forecast'](
                symbol=ticker_symbol,
                past=past,
                rf_fc=rf_fc,
                prophet_fc=pr_fc,
                blend_fc=blend_fc,
                lower_fc=pr_lower_fc,
                upper_fc=pr_upper_fc,
                forecast_start="2026-01-01",
            )
            st.pyplot(forecast_fig, use_container_width=True)
            # --- END PATCH ---
            
            # Store forecast results
            st.session_state.forecast_results = {
                'rf_future': rf_future_df,
                'prophet_future': prophet_future_df,
                'blend_future': blend_future_df
            }
            
            st.success("✅ Forecast completed successfully!")
            
        except Exception as e:
            st.error(f"❌ Forecast failed: {e}")
            st.exception(e)
    
    # Display cached data info
    if st.sidebar.checkbox("Show Cache Info"):
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 💾 Cache Status")
        
        cache_data = st.session_state.get('full_data')
        cache_features = st.session_state.get('features_data')
        cache_models = st.session_state.get('rf_model') is not None
        
        st.sidebar.markdown(f"**Data:** {'✅' if cache_data is not None else '❌'}")
        st.sidebar.markdown(f"**Features:** {'✅' if cache_features is not None else '❌'}")
        st.sidebar.markdown(f"**Models:** {'✅' if cache_models else '❌'}")
        
        # Show cache info for models
        if cache_models:
            st.sidebar.markdown("**Model Cache Status:**")
            st.sidebar.markdown("• Random Forest: ✅ Cached")
            st.sidebar.markdown("• Trend Model: ✅ Cached")
            st.sidebar.markdown("• Next run: 🚀 Instant (no retraining)")
        else:
            st.sidebar.markdown("**Model Cache Status:**")
            st.sidebar.markdown("• Models: ❌ Not cached")
            st.sidebar.markdown("• Next run: ⏳ Will train models")
        
        if st.sidebar.button("Clear Cache"):
            # Clear Streamlit caches
            st.cache_data.clear()
            st.cache_resource.clear()
            
            # Clear custom model cache
            try:
                train_models_on_cutoff.clear()
                st.success("✅ Model cache cleared successfully!")
            except Exception as e:
                st.warning(f"⚠️ Could not clear model cache: {e}")
            
            # Clear session state
            st.session_state.clear()
            st.rerun()

# Run the main application
if __name__ == "__main__":
    main()
