# Configuration settings for the Trading Bot

# Data Settings
TICKER = "BTC-USD"
PERIOD = "2y"  # Data period to fetch
INTERVAL = "1h" # Timeframe

# Model Settings
SEQ_LENGTH = 60 # Lookback period (hours)
EPOCHS = 50
BATCH_SIZE = 32
TEST_SIZE = 0.2

# Drive Settings
DRIVE_FOLDER_NAME = "TradingBotData"
CREDENTIALS_FILE = "client_secrets.json" # Expected if not in Colab
