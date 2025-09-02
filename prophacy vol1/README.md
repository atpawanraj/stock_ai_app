# 📈 Stock Forecast AI

A comprehensive Streamlit web application for stock price prediction using multiple machine learning models and time series forecasting techniques.

## 🚀 Features

- **Multi-Model Approach**: Combines Prophet, Auto-ARIMA, and Machine Learning models
- **Technical Indicators**: Generates 20+ technical indicators for enhanced analysis
- **Real-time Data**: Fetches live stock data from Yahoo Finance
- **Interactive UI**: Beautiful Streamlit interface with wide layout
- **Model Evaluation**: Comprehensive performance metrics and comparison
- **Fallback System**: Auto-ARIMA fallback if Prophet fails to load or train

## 🏗️ Project Structure

```
Stock Forecast AI/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .streamlit/
│   └── config.toml      # Streamlit configuration
├── src/                  # Source code modules
│   ├── __init__.py
│   ├── data_utils.py    # Data loading and preparation
│   ├── features.py       # Technical indicator generation
│   ├── models.py         # Model training and prediction
│   ├── evals.py          # Model evaluation and metrics
│   ├── blend.py          # Prediction blending and ensemble
│   └── plots.py          # Visualization and plotting
├── data/                 # Data storage (CSV files)
├── static/               # Static assets (images, etc.)
└── README.md            # This file
```

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd "Stock Forecast AI"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download sample data** (optional):
   ```bash
   # Download Apple stock data
   python -m src.download_data --ticker AAPL --start 2020-01-01 --end 2024-12-31 --out data/AAPL.csv
   
   # Download Indian stock data
   python -m src.download_data --ticker TATAMOTORS.NS --start 2010-01-01 --end 2024-12-31 --out data/TATAMOTORS.NS.csv
   ```

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## 🔧 Dependencies

The application uses the following key packages:

- **streamlit**: Web application framework
- **pandas & numpy**: Data manipulation and numerical computing
- **matplotlib**: Plotting and visualization
- **scikit-learn**: Machine learning models
- **yfinance**: Yahoo Finance data fetching
- **ta**: Technical analysis indicators
- **pmdarima**: Auto-ARIMA time series modeling
- **prophet**: Facebook's time series forecasting (with fallback)
- **cmdstanpy**: Required for Prophet

## ⚠️ Important Notes

### Prophet Installation
Prophet can be heavy to install and may require additional system dependencies. The application includes a **runtime fallback to Auto-ARIMA** if:
- Prophet fails to import
- Prophet model training fails
- Prophet prediction generation fails

This ensures the application remains functional even if Prophet encounters issues.

### Auto-ARIMA Fallback
When Prophet is unavailable, the system automatically falls back to Auto-ARIMA, which provides:
- Automatic parameter selection
- Seasonal decomposition
- Robust time series forecasting

## 🎯 Usage

1. **Launch the app** and navigate to the web interface
2. **Enter a stock symbol** (e.g., AAPL, GOOGL, MSFT)
3. **Select date range** for historical data
4. **Choose forecast horizon** (1-30 days)
5. **Select models** to use for prediction
6. **Generate forecast** and view results

## 📊 Model Details

### Time Series Models
- **Prophet**: Facebook's forecasting tool with seasonality detection
- **Auto-ARIMA**: Automatic ARIMA parameter selection with seasonal components

### Machine Learning Models
- **Random Forest**: Ensemble method with feature importance
- **Gradient Boosting**: Sequential boosting with regularization

### Technical Indicators
- Moving averages (SMA, EMA)
- Momentum indicators (RSI, MACD, Stochastic)
- Volatility indicators (Bollinger Bands, ATR)
- Volume indicators
- Trend strength indicators

## 📁 Data Management

### Data Format
The application expects CSV files with at least these columns:
- `Date`: Date in YYYY-MM-DD format
- `Close`: Closing stock price

### Downloading Data
Use the built-in download script to fetch data from Yahoo Finance:

```bash
# Basic usage
python -m src.download_data --ticker SYMBOL --start START_DATE --end END_DATE --out OUTPUT_PATH

# Examples
python -m src.download_data --ticker AAPL --start 2020-01-01 --end 2024-12-31 --out data/AAPL.csv
python -m src.download_data --ticker TATAMOTORS.NS --start 2010-01-01 --end 2024-12-31 --out data/TATAMOTORS.NS.csv
python -m src.download_data --ticker TSLA --start 2023-01-01 --end 2024-01-01 --out data/TSLA.csv
```

### Supported Tickers
- **US Stocks**: AAPL, GOOGL, MSFT, TSLA, AMZN, etc.
- **Indian Stocks**: TATAMOTORS.NS, INFY.NS, RELIANCE.NS, etc.
- **International**: Any ticker supported by Yahoo Finance

## 📈 Output Features

- **Price Forecasts**: Multi-day predictions with confidence intervals
- **Model Comparison**: Performance metrics across all models
- **Technical Analysis**: Comprehensive indicator visualization
- **Summary Statistics**: Historical and forecast statistics
- **Interactive Plots**: Zoomable charts and comparisons

## 🚨 Disclaimer

This application is for **educational and research purposes only**. Stock predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always:
- Conduct thorough research
- Consult financial advisors
- Consider multiple data sources
- Understand market risks

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

## 📄 License

This project is open source and available under the MIT License.

## 🔗 Links

- **Streamlit**: https://streamlit.io/
- **Prophet**: https://facebook.github.io/prophet/
- **Yahoo Finance**: https://finance.yahoo.com/
- **Technical Analysis**: https://github.com/bukosabino/ta

---

**Happy Forecasting! 📈✨**
