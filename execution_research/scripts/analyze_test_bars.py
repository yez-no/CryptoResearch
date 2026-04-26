"""Quick summary of selected_test_bars.csv for diagnostic analysis."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Pastikan root project ada di path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

CSV_PATH = PROJECT_ROOT / "execution_research" / "results" / "selected_test_bars.csv"

def main():
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    print(f"Total baris: {len(df)}")

    # Hanya baris dengan sinyal entry (entry_signal != 0)
    entries = df[df["entry_signal"] != 0].copy()
    print(f"Baris dengan sinyal entry: {len(entries)}")

    # Group berdasarkan regime
    print("\n=== Distribusi Sinyal per Rezim ===")
    regime_counts = entries["regime"].value_counts()
    print(regime_counts.to_string())

    print("\n=== Hit Rate (pnl_bar > 0) per Rezim ===")
    for regime in regime_counts.index:
        subset = entries[entries["regime"] == regime]
        if len(subset) == 0:
            continue
        hit = (subset["pnl_bar"] > 0).mean()
        avg_pnl = subset["pnl_bar"].mean()
        print(f"{regime}: n={len(subset)}, hit_rate={hit:.4f}, avg_pnl_bar={avg_pnl:.6f}")

    # Long vs Short
    print("\n=== Long vs Short ===")
    long_entries = entries[entries["entry_signal"] == 1]
    short_entries = entries[entries["entry_signal"] == -1]
    print(f"Long: {len(long_entries)}, avg_pnl={long_entries['pnl_bar'].mean():.6f}, hit_rate={(long_entries['pnl_bar'] > 0).mean():.4f}")
    print(f"Short: {len(short_entries)}, avg_pnl={short_entries['pnl_bar'].mean():.6f}, hit_rate={(short_entries['pnl_bar'] > 0).mean():.4f}")

if __name__ == "__main__":
    main()