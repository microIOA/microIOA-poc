"""
Run economy optimization and save results.
"""
from src.balance_microdata import balance


def main():
    balance.optimize_economy(steps=10001, lr=0.1, save_dir='./data')


if __name__ == "__main__":
    main()