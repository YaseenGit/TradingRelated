import os
import numpy as np
import pandas as pd
from datetime import datetime
from drive_manager import DriveManager
from data_loader import DataLoader
from model import TradingModel
from config import *

class TradingEngine:
    def __init__(self):
        self.drive = DriveManager()
        self.loader = DataLoader()
        self.model_filename = "btc_usd_lstm.h5"
        self.model_path = os.path.join(os.getcwd(), self.model_filename)
        self.log_filename = "signals_log.csv"

    def train(self):
        print("Initiating training process...")
        # Fetch data
        df = self.loader.fetch_data()
        df = self.loader.add_indicators(df)

        # Prepare
        # We assume we want to predict the Close price using the features defined in DataLoader
        data = self.loader.prepare_data(df, training=True)
        X, y = self.loader.create_sequences(data)

        if len(X) == 0:
            print("Not enough data to create sequences.")
            return

        # Split
        split = int(len(X) * (1 - TEST_SIZE))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Initialize Model
        # Input shape: (Time Steps, Features)
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = TradingModel(input_shape=input_shape)

        # Train
        model.train(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))

        # Save locally then upload
        model.save_model(self.model_path)
        self.drive.upload_file(self.model_path)
        print("Training complete and model uploaded.")

    def generate_signal(self):
        print("Generating signal...")
        # 1. Ensure we have the model
        if not os.path.exists(self.model_path):
             print("Model not found locally. Attempting to download from Drive...")
             if not self.drive.download_file(self.model_filename, self.model_path):
                 print("Model not found in Drive. Please train the model first.")
                 return

        # 2. Fetch latest data (enough to cover sequence length + indicators)
        # We fetch full period to ensure scaler fits similarly to training
        try:
            df = self.loader.fetch_data()
            df = self.loader.add_indicators(df)
        except Exception as e:
            print(f"Error fetching data: {e}")
            return

        # 3. Prepare data (Re-fit scaler on history to match training distribution)
        scaled_data = self.loader.prepare_data(df, training=True)

        # 4. Get last sequence
        if len(scaled_data) < SEQ_LENGTH:
            print("Not enough data for prediction.")
            return

        last_sequence = scaled_data[-SEQ_LENGTH:]
        last_sequence = np.expand_dims(last_sequence, axis=0) # Reshape to (1, SEQ_LENGTH, Features)

        # 5. Load model and predict
        # We instantiate with a dummy shape; load_model will replace the internal model
        temp_model = TradingModel(input_shape=(SEQ_LENGTH, scaled_data.shape[1]))
        temp_model.load_model(self.model_path)

        predicted_scaled = temp_model.predict(last_sequence)

        # Inverse transform.
        # If we have multiple features, we need to handle the shape.
        # DataLoader currently uses only 'Close' as feature if configured so,
        # but let's make it robust.
        # If predicted is (1, 1) and scaler expects (1, 1), it's fine.
        # If scaler expects (1, N), we need to dummy pad.
        # But our model output layer is Dense(1), implying we predict 1 value (Close).
        # We need to inverse transform just that value if the scaler was fit on only Close.
        # If scaler fit on multiple cols, we can't easily inverse just one without padding.
        # DataLoader.prepare_data uses self.feature_columns.
        # If feature_columns=['Close'], then scaler is 1D.

        predicted_price = self.loader.inverse_transform(predicted_scaled)[0][0]

        current_price = df['Close'].iloc[-1]

        # 6. Logic
        signal = "HOLD"
        # Simple threshold logic
        threshold = 0.005 # 0.5% move
        if predicted_price > current_price * (1 + threshold):
            signal = "BUY"
        elif predicted_price < current_price * (1 - threshold):
            signal = "SELL"

        print(f"[{datetime.now()}] Current: {current_price:.2f}, Predicted: {predicted_price:.2f}, Signal: {signal}")

        # 7. Log to Drive
        self.log_signal(current_price, predicted_price, signal)

    def log_signal(self, current, predicted, signal):
        # Download existing log if possible to append
        if self.drive.download_file(self.log_filename, self.log_filename):
            mode = 'a'
            header = False
        else:
            mode = 'w'
            header = True

        with open(self.log_filename, mode) as f:
            if header:
                f.write("Timestamp,Current_Price,Predicted_Price,Signal\n")
            f.write(f"{datetime.now()},{current},{predicted},{signal}\n")

        self.drive.upload_file(self.log_filename)
        print("Signal logged to Drive.")
