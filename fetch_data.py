import yfinance as yf
import pandas as pd
import os

def fetch_data(symbol="BTC-USD", start_date="2018-01-01", end_date=None, interval="1d"):
    """
    Fetches historical data from Yahoo Finance and saves it to a CSV file.
    """
    print(f"Fetching data for {symbol} from {start_date} to {end_date if end_date else 'now'}...")

    try:
        df = yf.download(symbol, start=start_date, end=end_date, interval=interval, progress=False)

        if df.empty:
            print("No data fetched. Check your internet connection or ticker symbol.")
            return

        # yfinance often returns MultiIndex columns (Price, Ticker). We need to flatten them if necessary.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure we have the standard columns expected by gym-anytrading (Open, High, Low, Close, Volume)
        # yfinance returns: Open, High, Low, Close, Adj Close, Volume
        # Rename if necessary or just keep them. gym-anytrading looks for 'Close' by default or 'Open', 'High', 'Low', 'Close'

        # Reset index to make Date a column, which is often easier for processing later,
        # though gym-anytrading often wants Date as index. We'll save it with Date as index.
        # But let's print head to verify.

        print(f"Fetched {len(df)} rows.")
        print(df.head())

        output_file = "btc_data.csv"
        df.to_csv(output_file)
        print(f"Data saved to {output_file}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    fetch_data()
