import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
import os
import numpy as np

class TradingModel:
    def __init__(self, input_shape):
        self.input_shape = input_shape
        self.model = self.build_model()

    def build_model(self):
        model = Sequential()
        model.add(Input(shape=self.input_shape))
        # First LSTM layer with Dropout regularisation
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))

        # Second LSTM layer
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))

        # Third LSTM layer
        model.add(LSTM(units=50))
        model.add(Dropout(0.2))

        # Output layer
        # Predicting the next closing price
        model.add(Dense(units=1))

        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    def train(self, X_train, y_train, epochs=50, batch_size=32, validation_data=None):
        print("Starting training...")
        # Use a callback to stop early if needed, but for now simple fit
        history = self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=validation_data, verbose=1)
        return history

    def predict(self, X):
        return self.model.predict(X)

    def save_model(self, filepath):
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        if os.path.exists(filepath):
            self.model = load_model(filepath)
            print(f"Model loaded from {filepath}")
        else:
            print(f"Model file {filepath} not found. Starting with a fresh model.")
