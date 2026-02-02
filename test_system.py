import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import pandas as pd
import numpy as np

# Mock external dependencies to test imports and basic logic
# We need to mock them BEFORE importing our modules if they import them at top level
# But our modules import them inside methods or checks, mostly.
# DriveManager imports pydrive2 inside methods or try/except block, except for type hints if any.
# Let's mock them to be safe.

class TestTradingSystem(unittest.TestCase):

    def test_imports(self):
        """Test that all modules can be imported without error."""
        try:
            from drive_manager import DriveManager
            from data_loader import DataLoader
            from model import TradingModel
            from engine import TradingEngine
        except ImportError as e:
            self.fail(f"Import failed: {e}")

    @patch('yfinance.download')
    def test_data_loader(self, mock_download):
        from data_loader import DataLoader

        # Mock data
        dates = pd.date_range(start='2022-01-01', periods=100, freq='h')
        mock_df = pd.DataFrame({
            'Close': np.random.rand(100) * 10000 + 20000,
            'Open': np.random.rand(100),
            'High': np.random.rand(100),
            'Low': np.random.rand(100),
            'Volume': np.random.rand(100)
        }, index=dates)
        mock_download.return_value = mock_df

        loader = DataLoader()
        data = loader.fetch_data(ticker="BTC-USD")
        self.assertFalse(data.empty)

        # Test indicators
        data_with_ind = loader.add_indicators(data)
        self.assertIn('RSI', data_with_ind.columns)

        # Test prepare
        scaled = loader.prepare_data(data_with_ind)
        self.assertEqual(scaled.shape[1], 1) # Should be 1 feature (Close)

    def test_model_build(self):
        from model import TradingModel
        # Basic LSTM input shape (TimeSteps, Features)
        model = TradingModel(input_shape=(60, 1))
        self.assertIsNotNone(model.model)
        # Check output shape
        self.assertEqual(model.model.output_shape, (None, 1))

if __name__ == '__main__':
    unittest.main()
