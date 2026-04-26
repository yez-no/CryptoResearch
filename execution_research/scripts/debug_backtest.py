"""Debug backtest entry logic on a small subset of test data."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import (
    load_execution_dataset, slice_timeframe, BacktestConfig, BacktestParams, run_backtest
)

def main():
    import json
    with open(EXECUTION_ROOT / "config" / "execution_params.json", 'r') as f:
        payload = json.load(f)

    cfg = BacktestConfig(
        entry_regimes=payload.get("execution", {}).get("entry_regimes", []),
        exit_regimes=payload.get("execution", {}).get("exit_regimes", ["volatile_choppy", "quiet_ranging"]),
    )

    data_paths = {
        "layer2_dataset_csv": payload["data"]["layer2_dataset_csv"],
        "ofi_csv": payload["data"]["ofi_csv"],
        "regime_csv": payload["data"]["regime_csv"],
        "regime_column": payload["data"].get("regime_column", "regime_label"),
    }

    loaded = load_execution_dataset(**data_paths, execution_cfg=cfg)
    
    # Ambil hanya 1000 bar pertama test set untuk debugging
    df = slice_timeframe(loaded.frame, start="2025-01-01", end="2025-01-10").copy()
    print(f"Debug data: {len(df)} rows")
    
    # Gunakan threshold longgar untuk memastikan ada sinyal
    params = BacktestParams(p_long=0.5, p_short=-0.5, window_bars=96, atr_k=2.0)
    result = run_backtest(df, params, config=cfg, equity_start=100000.0)
    
    print(f"\nMetrics: {json.dumps(result.metrics, indent=2)}")
    print(f"\nBars with signals: {result.bars['entry_signal'].abs().sum()}")
    
    # Cek score pada setiap bar
    df2 = result.bars.copy()
    df2['ema2'] = df2['close'].ewm(span=2, adjust=False).mean()
    df2['momentum'] = (df2['close'] - df2['ema2']) / df2['close']
    df2['ofi_norm'] = df2['ofi'] / df2['close']
    df2['score'] = 8.85 * df2['momentum'] + 2.16 * df2['ofi_norm']
    
    print("\nFirst 10 rows with score:")
    print(df2[['timestamp', 'score', 'regime', 'l1_size_multiplier', 'l2_size_multiplier']].head(10))

if __name__ == "__main__":
    main()