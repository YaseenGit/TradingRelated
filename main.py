import argparse
import time
from engine import TradingEngine

def main():
    parser = argparse.ArgumentParser(description="Professional BTC-USD Trading Neural Network")
    parser.add_argument('mode', type=str, choices=['train', 'predict', 'auto'], help="Mode of operation: 'train' model, 'predict' once, or 'auto' for continuous loop.")

    args = parser.parse_args()

    engine = TradingEngine()

    if args.mode == 'train':
        engine.train()
    elif args.mode == 'predict':
        engine.generate_signal()
    elif args.mode == 'auto':
        print("Starting automatic trading loop (Hourly)...")
        while True:
            try:
                engine.generate_signal()
            except Exception as e:
                print(f"An error occurred: {e}")

            # Wait for 1 hour
            print("Sleeping for 1 hour...")
            time.sleep(3600)

if __name__ == "__main__":
    main()
