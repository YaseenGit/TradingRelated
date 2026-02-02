# Professional BTC-USD Trading Bot

This is a neural network-based trading bot that generates hourly signals for BTC-USD. It uses LSTM (Long Short-Term Memory) to predict price movements and saves all data (models, logs) to Google Drive, ensuring persistence across different environments (Google Colab, GCloud, Local).

## Features

- **Hourly Signals**: Generates BUY/SELL/HOLD signals based on price prediction.
- **Deep Learning**: Uses a 3-layer LSTM model implemented in TensorFlow/Keras.
- **Google Drive Integration**: Automatically saves models and signal logs to Drive.
- **Environment Agnostic**: Runs on Google Colab, Linux, Windows, or Cloud VMs.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Google Drive Setup**
   The bot needs access to your Google Drive to save data.

   **Option A: Google Colab**
   - Just run the script. It will ask for permission to mount your Drive automatically.

   **Option B: Service Account (Recommended for Cloud/Servers)**
   1. Go to Google Cloud Console > IAM & Admin > Service Accounts.
   2. Create a service account and download the JSON key.
   3. Rename the file to `service_account.json` and place it in the project root.
   4. Share the Google Drive folder "TradingBotData" (create it if not exists) with the service account's email address.

   **Option C: OAuth Client (Local Machine)**
   1. Create an OAuth 2.0 Client ID in Google Cloud Console.
   2. Download the `client_secrets.json` and place it in the project root.
   3. The first time you run the bot, a browser window will open to authenticate.

## Usage

**Train the Model**
```bash
python main.py train
```
This will fetch 2 years of data, train the LSTM model, and save `btc_usd_lstm.h5` to your Drive.

**Generate a Single Signal**
```bash
python main.py predict
```
This downloads the model from Drive, fetches the latest data, and logs the signal to `signals_log.csv` on Drive.

**Run Continuously**
```bash
python main.py auto
```
Runs the bot in a loop, generating a signal every hour.

## Configuration

Edit `config.py` to change:
- `TICKER`: Asset to trade (default: BTC-USD)
- `SEQ_LENGTH`: Lookback period for the model (default: 60 hours)
- `EPOCHS`: Training epochs
