"""Investigate why signals remain scarce despite relaxed thresholds."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import (
    load_execution_dataset,
    slice_timeframe,
    BacktestConfig,
    BacktestParams,
    load_execution_config,
    _rolling_quantile,
)

CONFIG_PATH = EXECUTION_ROOT / "config" / "execution_params.json"

def main():
    # 1. Muat konfigurasi & dataset
    payload = load_execution_config(CONFIG_PATH)
    cfg = BacktestConfig(
        base_size=1.0,
        entry_regimes=[],
        periods_per_year=35040,
        regime_multipliers={
            "quiet_trending": 1.0,
            "volatile_trending": 0.75,
            "quiet_ranging": 0.0,
            "volatile_choppy": 0.0,
        },
    )

    data_paths = {
        "layer2_dataset_csv": payload["data"]["layer2_dataset_csv"],
        "ofi_csv": payload["data"]["ofi_csv"],
        "regime_csv": payload["data"]["regime_csv"],
        "regime_column": payload["data"].get("regime_column", "regime_label"),
    }

    loaded = load_execution_dataset(**data_paths, execution_cfg=cfg)
    test_start = payload["splits"]["test_start"]
    test_end = payload["splits"]["test_end"]
    frame = slice_timeframe(loaded.frame, start=test_start, end=test_end)

    # 2. Hitung quantile (threshold dinamis)
    p_long = 0.75
    p_short = 0.40
    window = 96
    frame["q_long"] = _rolling_quantile(frame["ofi"], window=window, q=p_long)
    frame["q_short"] = _rolling_quantile(frame["ofi"], window=window, q=p_short)

    # 3. Analisis sinyal yang mungkin terjadi
    valid = frame.dropna(subset=["ofi", "q_long", "q_short"]).copy()
    valid["condition_long"] = valid["ofi"] > valid["q_long"]
    valid["condition_short"] = valid["ofi"] < valid["q_short"]

    regime = valid["regime"].astype(str)
    l1 = valid["l1_size_multiplier"].fillna(1.0)
    l2 = valid["l2_size_multiplier"].fillna(1.0)

    def regime_multiplier(r):
        return {
            "quiet_trending": 1.0,
            "volatile_trending": 0.75,
            "quiet_ranging": 0.0,
            "volatile_choppy": 0.0,
        }.get(r, 0.0)

    m_regime = regime.apply(regime_multiplier)

    # Sinyal bisa terjadi jika kondisi terpenuhi DAN sizing > 0
    valid["size_allowed"] = (m_regime * l1 * l2) > 0.0
    valid["long_possible"] = valid["condition_long"] & valid["size_allowed"]
    valid["short_possible"] = valid["condition_short"] & valid["size_allowed"]
    valid["any_possible"] = valid["long_possible"] | valid["short_possible"]

    # 4. Hitung frekuensi
    total_bars = len(valid)
    total_with_condition = int(valid["condition_long"].sum() + valid["condition_short"].sum())
    total_with_condition_and_size = int(valid["any_possible"].sum())

    print(f"Total bar valid: {total_bars}")
    print(f"Bar yang memenuhi kondisi LONG: {valid['condition_long'].sum()}")
    print(f"Bar yang memenuhi kondisi SHORT: {valid['condition_short'].sum()}")
    print(f"Bar yang memenuhi kondisi LONG atau SHORT: {total_with_condition}")
    print(f"Bar yang memenuhi kondisi DAN memiliki size > 0: {total_with_condition_and_size}")

    # Breakdown per regime
    print("\n=== Breakdown per Regime ===")
    for regime_name in ["quiet_trending", "volatile_trending", "quiet_ranging", "volatile_choppy"]:
        subset = valid[regime == regime_name]
        if len(subset) == 0:
            continue
        cond_long = int(subset["condition_long"].sum())
        cond_short = int(subset["condition_short"].sum())
        size_ok = int(subset["size_allowed"].sum())
        possible = int(subset["any_possible"].sum())
        print(f"{regime_name}: bar={len(subset)}, long_condition={cond_long}, "
              f"short_condition={cond_short}, size_allowed={size_ok}, possible={possible}")

if __name__ == "__main__":
    main()