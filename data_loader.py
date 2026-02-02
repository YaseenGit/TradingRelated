import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from config import TICKER, PERIOD, INTERVAL, SEQ_LENGTH

class DataLoader:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns = ['Close'] # Can be expanded to ['Close', 'RSI', 'EMA_20']

    def fetch_data(self, ticker=TICKER, period=PERIOD, interval=INTERVAL):
        print(f"Fetching data for {ticker} ({period}, {interval})...")
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data.empty:
            raise ValueError(f"No data fetched for {ticker}. Check ticker or internet connection.")
        return data

    def add_indicators(self, df):
        df = df.copy()
        # Ensure we work with Close price
        # yfinance might return MultiIndex if multiple tickers, but here we expect one.
        if isinstance(df.columns, pd.MultiIndex):
             df.columns = df.columns.droplevel(1)

        df['Close'] = df['Close'].astype(float)

        # Simple Moving Average
        df['SMA_50'] = df['Close'].rolling(window=50).mean()

        # Exponential Moving Average
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # Drop NaNs created by indicators
        df.dropna(inplace=True)
        return df

    def prepare_data(self, df, training=True):
        # Select features
        data = df[self.feature_columns].values

        if training:
            scaled_data = self.scaler.fit_transform(data)
        else:
            # For inference, we use the already fitted scaler
            # Note: In a production system, you load the scaler.
            # Here, we assume the DataLoader is kept alive or re-fit on same history.
            scaled_data = self.scaler.transform(data)

        return scaled_data

    def create_sequences(self, data, seq_length=SEQ_LENGTH):
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:(i + seq_length)])
            y.append(data[i + seq_length])
        return np.array(X), np.array(y)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
