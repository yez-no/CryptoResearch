"""Quick investigation of combined score distribution."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import load_execution_dataset, slice_timeframe

CONFIG_PATH = EXECUTION_ROOT / "config" / "execution_params.json"

def main():
    # 1. Muat dataset
    import json
    with open(CONFIG_PATH, 'r') as f:
        payload = json.load(f)

    data_paths = {
        "layer2_dataset_csv": payload["data"]["layer2_dataset_csv"],
        "ofi_csv": payload["data"]["ofi_csv"],
        "regime_csv": payload["data"]["regime_csv"],
        "regime_column": payload["data"].get("regime_column", "regime_label"),
    }

    loaded = load_execution_dataset(**data_paths)

    # 2. Ambil subset test set saja untuk kecepatan
    test_start = payload["splits"]["test_start"]
    test_end = payload["splits"]["test_end"]
    df = slice_timeframe(loaded.frame, start=test_start, end=test_end).copy()

    # 3. Hitung skor gabungan
    df["ema2"] = df["close"].ewm(span=2, adjust=False).mean()
    df["momentum"] = (df["close"] - df["ema2"]) / df["close"]
    df["ofi_norm"] = df["ofi"] / df["close"]
    df["score"] = 8.85 * df["momentum"] + 2.16 * df["ofi_norm"]

    # 4. Distribusi skor
    valid = df.dropna(subset=["score"])
    print(f"Total bar di test set: {len(valid)}")
    print(f"Skor - mean: {valid['score'].mean():.6f}, std: {valid['score'].std():.6f}")
    print(f"Skor - min: {valid['score'].min():.6f}, max: {valid['score'].max():.6f}")
    print(f"Skor - P1: {valid['score'].quantile(0.01):.6f}, P99: {valid['score'].quantile(0.99):.6f}")
    
    # 5. Berapa banyak bar yang di atas/bawah threshold tertentu
    for threshold in [0.5, 1.0, 1.5, 2.0, 2.5, -0.5, -1.0, -1.5, -2.0, -2.5]:
        if threshold > 0:
            count = (valid["score"] > threshold).sum()
        else:
            count = (valid["score"] < threshold).sum()
        pct = count / len(valid) * 100
        print(f"  Threshold {threshold:+5.1f}: {count:6d} bar ({pct:5.2f}%)")

if __name__ == "__main__":
    main()