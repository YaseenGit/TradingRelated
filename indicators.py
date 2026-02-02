import pandas as pd
import ta

def add_indicators(df):
    """
    Adds technical indicators to the DataFrame using the 'ta' library.
    Expects columns: 'Close', 'High', 'Low', 'Volume'.
    """
    df = df.copy()

    # Ensure columns are numeric
    for col in ['Close', 'High', 'Low', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop NaNs created by coercion
    df.dropna(inplace=True)

    # 1. Momentum Indicator: RSI
    df['RSI'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()

    # 2. Trend Indicators: SMA and EMA
    df['SMA_20'] = ta.trend.SMAIndicator(close=df['Close'], window=20).sma_indicator()
    df['SMA_50'] = ta.trend.SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['EMA_12'] = ta.trend.EMAIndicator(close=df['Close'], window=12).ema_indicator()
    df['EMA_26'] = ta.trend.EMAIndicator(close=df['Close'], window=26).ema_indicator()

    # 3. MACD
    macd = ta.trend.MACD(close=df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()

    # 4. Volatility: Bollinger Bands
    bollinger = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_High'] = bollinger.bollinger_hband()
    df['BB_Low'] = bollinger.bollinger_lband()
    df['BB_Mid'] = bollinger.bollinger_mavg()
    df['BB_Width'] = bollinger.bollinger_wband()

    # 5. Volatility: ATR (Average True Range)
    df['ATR'] = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range()

    # 6. Volume: OBV (On-Balance Volume)
    df['OBV'] = ta.volume.OnBalanceVolumeIndicator(close=df['Close'], volume=df['Volume']).on_balance_volume()

    # Fill NaN values (resulting from window lookbacks)
    # Forward fill then Backward fill or just drop.
    # For training, dropping the initial rows is safer to avoid artifacts.
    df.dropna(inplace=True)

    return df

if __name__ == "__main__":
    # Test
    df = pd.read_csv("btc_data.csv", index_col="Date", parse_dates=True)
    print(f"Original shape: {df.shape}")
    df_new = add_indicators(df)
    print(f"Shape with indicators: {df_new.shape}")
    print("New columns:", df_new.columns.tolist())
    print(df_new.head())
