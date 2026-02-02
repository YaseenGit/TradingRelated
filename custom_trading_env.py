import gymnasium as gym
import numpy as np
from gym_anytrading.envs import StocksEnv, Actions, Positions

class CustomStocksEnv(StocksEnv):
    def __init__(self, df, window_size, frame_bound):
        super().__init__(df, window_size, frame_bound)

        # Add transaction fee (e.g., 0.1% per trade)
        self.trade_fee_bid_percent = 0.001  # 0.1%
        self.trade_fee_ask_percent = 0.001  # 0.1%

    def _process_data(self):
        start = self.frame_bound[0] - self.window_size
        end = self.frame_bound[1]

        prices = self.df.loc[:, 'Close'].to_numpy()[start:end]
        signal_features = self.df.to_numpy()[start:end]

        return prices, signal_features

    def _calculate_reward(self, action):
        step_reward = 0

        trade = False
        if ((action == Actions.Buy.value) and (self._position == Positions.Short)) or \
           ((action == Actions.Sell.value) and (self._position == Positions.Long)):
            trade = True

        if trade:
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]
            price_diff = current_price - last_trade_price

            if self._position == Positions.Long: # We were Long, now Selling (Short)
                # Realized Profit
                step_reward += price_diff

                # Subtract fees (Exit only, as Entry was paid on entry)
                exit_fee = current_price * self.trade_fee_bid_percent
                step_reward -= exit_fee

            elif self._position == Positions.Short: # We were Short/Flat, now Buying (Long)
                # Entering Long.
                # Deduct entry fee immediately to reflect cost
                entry_fee = current_price * self.trade_fee_ask_percent
                step_reward -= entry_fee

        return step_reward

    def _update_profit(self, action):
        trade = False
        if ((action == Actions.Buy.value) and (self._position == Positions.Short)) or \
           ((action == Actions.Sell.value) and (self._position == Positions.Long)):
            trade = True

        # Check if done (end of episode)
        done = self._current_tick >= self._end_tick

        if trade or done:
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]

            if self._position == Positions.Long:
                # Closing Long
                # Multiplier update with fees
                # (current * (1 - fee_bid)) / (last * (1 + fee_ask))

                fee_mult = (1 - self.trade_fee_bid_percent) / (1 + self.trade_fee_ask_percent)
                self._total_profit = self._total_profit * (current_price / last_trade_price) * fee_mult

    def max_possible_profit(self):
        return super().max_possible_profit()
