"""Readiness check for mean reversion strategy in quiet_ranging."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import load_execution_dataset, BacktestConfig

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "mr_config.json"

def main():
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)

    cfg = BacktestConfig(entry_regimes=[], periods_per_year=35040)

    data_paths = {
        "layer2_dataset_csv": config["data"]["layer2_dataset_csv"],
        "ofi_csv": config["data"]["ofi_csv"],
        "regime_csv": config["data"]["regime_csv"],
        "regime_column": config["data"]["regime_column"],
    }

    loaded = load_execution_dataset(**data_paths, execution_cfg=cfg)
    df = loaded.frame.copy()

    # 1. Coverage check
    total_bars = len(df)
    quiet_ranging_bars = int((df["regime"] == "quiet_ranging").sum())
    ofi_null = int(df["ofi"].isna().sum())
    
    print(f"Total bars: {total_bars}")
    print(f"Quiet_ranging bars: {quiet_ranging_bars} ({quiet_ranging_bars/total_bars*100:.1f}%)")
    print(f"OFI nulls: {ofi_null}")

    # 2. Sinyal coverage
    df["ofi_pct"] = df["ofi"].shift(1).rolling(672, min_periods=672).rank(pct=True)
    valid = df[(df["regime"] == "quiet_ranging") & df["ofi_pct"].notna()]
    
    short_signals = int((valid["ofi_pct"] > 0.90).sum())
    long_signals = int((valid["ofi_pct"] < 0.10).sum())
    
    print(f"\nValid bars in quiet_ranging: {len(valid)}")
    print(f"Short signals (OFI > P90): {short_signals}")
    print(f"Long signals (OFI < P10): {long_signals}")
    print(f"Total signals: {short_signals + long_signals}")

    # 3. Gate checks
    checks = {
        "quiet_ranging_coverage_pct": quiet_ranging_bars / total_bars * 100,
        "ofi_coverage": total_bars - ofi_null,
        "min_signals": short_signals + long_signals >= 500,
    }

    status = "READY" if (checks["min_signals"] and checks["quiet_ranging_coverage_pct"] > 5) else "FAIL"
    
    result = {
        "date_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": status,
        "checks": checks,
        "next_action": "Proceed to evaluation" if status == "READY" else "Fix data issues"
    }

    out_path = Path(__file__).resolve().parents[1] / "results" / "mr_readiness.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"\nReadiness saved: {out_path}")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()