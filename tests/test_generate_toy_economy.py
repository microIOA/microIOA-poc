import os
import shutil

from src.balance_microdata import balance


def test_optimize():
    save_dir = './data_tmp'
    balance.optimize_economy(steps=10, lr=0.1, save_dir=save_dir)
    shutil.rmtree(save_dir, ignore_errors=True)