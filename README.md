# Blackrock-Level Bitcoin Trading Bot

This project implements a sophisticated Reinforcement Learning trading bot for Bitcoin using `stable-baselines3`, `gym-anytrading`, and advanced technical indicators.

## Features

- **Robust Data Fetching**: Retrieves historical BTC-USD data from Yahoo Finance.
- **Advanced Feature Engineering**: Adds technical indicators including RSI, MACD, Bollinger Bands, ATR, OBV, and Moving Averages to give the agent market context.
- **Custom Trading Environment**: Enhances the standard `gym-anytrading` environment with transaction fees and risk-aware reward calculations.
- **PPO Agent**: Uses Proximal Policy Optimization (PPO) to learn profitable trading strategies.
- **Backtesting & Visualization**: Automatically backtests the trained model on unseen data and generates performance plots.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Fetch data:
   ```bash
   python fetch_data.py
   ```

3. Train the model:
   ```bash
   python train.py
   ```
   This will train the agent for 50,000 timesteps (adjustable) and save the model to `models/PPO`. It will also output a backtest plot `backtest_result.png`.

## Files

- `fetch_data.py`: Downloads historical data.
- `indicators.py`: Adds technical indicators to the dataset.
- `custom_trading_env.py`: Custom Gymnasium environment for trading with fees.
- `train.py`: Main script to train and evaluate the agent.
- `requirements.txt`: List of dependencies.

## Performance

The bot aims to maximize risk-adjusted returns. In initial tests, it demonstrated the ability to capture market trends (e.g., buying and holding during bull runs). Performance can be further improved by tuning hyperparameters (learning rate, network architecture) and increasing training steps.
