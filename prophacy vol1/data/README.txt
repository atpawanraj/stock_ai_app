DATA DIRECTORY

Place pre-downloaded CSV files here with columns at least [Date, Close], sorted ascending by Date.

Required CSV Format:
- Date column: Date in YYYY-MM-DD format
- Close column: Closing stock price
- Additional columns (Open, High, Low, Volume) are optional but recommended

Example filenames:
- TATAMOTORS.NS.csv
- INFY.NS.csv  
- RELIANCE.NS.csv
- TSLA.csv
- AAPL.csv

CSV Structure Example:
Date,Close,Open,High,Low,Volume
2020-01-01,100.50,99.80,101.20,99.50,1000000
2020-01-02,101.20,100.50,102.00,100.40,1200000
...

Note: Use the download script in src/download_data.py to automatically download data from Yahoo Finance.
