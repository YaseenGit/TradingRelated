import pandas as pd
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os
import matplotlib.pyplot as plt
import numpy as np

from custom_trading_env import CustomStocksEnv, Actions, Positions
from indicators import add_indicators

# Create directories
models_dir = "models/PPO"
log_dir = "logs"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

def train():
    # 1. Load and Process Data
    print("Loading data...")
    if not os.path.exists("btc_data.csv"):
        print("btc_data.csv not found. Please run fetch_data.py.")
        return

    df = pd.read_csv("btc_data.csv", index_col="Date", parse_dates=True)

    # Feature Engineering
    print("Adding indicators...")
    df = add_indicators(df)
    print(f"Data shape after feature engineering: {df.shape}")

    # 2. Define Environment
    window_size = 20 # increased window size for more context
    train_len = int(len(df) * 0.8)

    # Create the environment function
    def make_env():
        return CustomStocksEnv(df=df, window_size=window_size, frame_bound=(window_size, train_len))

    # Vectorize the environment
    env = DummyVecEnv([make_env])
    # Normalize observations and rewards
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 3. Initialize Model
    # We use a slightly larger network and lower learning rate for stability
    policy_kwargs = dict(net_arch=[128, 128])
    model = PPO("MlpPolicy", env, verbose=1,
                tensorboard_log=log_dir,
                learning_rate=0.0003,
                ent_coef=0.01, # Encourage exploration
                policy_kwargs=policy_kwargs)

    # 4. Training
    TIMESTEPS = 50000
    print(f"Training for {TIMESTEPS} timesteps...")

    # Eval environment (must be normalized too)
    # We use the same normalization stats as the training env?
    # Ideally yes, but syncing is complex. We will let it maintain its own stats or just normalize independently.
    # For robust eval, we should use a separate VecNormalize.
    eval_env_maker = lambda: CustomStocksEnv(df=df, window_size=window_size, frame_bound=(train_len, len(df)))
    eval_env = DummyVecEnv([eval_env_maker])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.)

    eval_callback = EvalCallback(eval_env, best_model_save_path=models_dir,
                                 log_path=log_dir, eval_freq=5000,
                                 deterministic=True, render=False)

    model.learn(total_timesteps=TIMESTEPS, callback=eval_callback)

    # Save final model and normalization stats
    model.save(f"{models_dir}/ppo_btc_final")
    env.save(f"{models_dir}/vec_normalize.pkl")
    print("Training complete.")

    # 5. Backtest/Evaluation
    print("Starting evaluation on test set...")

    # Create test env
    test_env = CustomStocksEnv(df=df, window_size=window_size, frame_bound=(train_len, len(df)))

    # Wrap it exactly like training env and load stats
    # We need to wrap it in DummyVecEnv first
    test_vec_env = DummyVecEnv([lambda: test_env])
    test_vec_env = VecNormalize.load(f"{models_dir}/vec_normalize.pkl", test_vec_env)
    test_vec_env.training = False # Do not update stats during test
    test_vec_env.norm_reward = False # Do not normalize rewards during test (we want real money stats)

    obs = test_vec_env.reset()

    action_stats = {0: 0, 1: 0}

    while True:
        action, _states = model.predict(obs, deterministic=True)
        # action is array from vec env
        scalar_action = action[0]
        action_stats[int(scalar_action)] += 1

        obs, reward, done, info = test_vec_env.step(action)

        if done[0]:
            break

    print("Evaluation finished.")
    print(f"Action distribution: {action_stats}")
    print(f"Total Profit: {test_env._total_profit}")

    # Plotting
    plt.figure(figsize=(15, 6))
    plt.cla()
    test_env.render_all()
    plt.savefig("backtest_result.png")
    print("Backtest plot saved to backtest_result.png")

if __name__ == "__main__":
    train()
