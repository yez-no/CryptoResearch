"""Reverse-engineer baseline entry rules using logistic regression."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import (
    load_execution_dataset,
    slice_timeframe,
    BacktestConfig,
    load_execution_config,
)

CONFIG_PATH = EXECUTION_ROOT / "config" / "execution_params.json"

def main():
    # 1. Muat dataset yang sama dengan backtest
    payload = load_execution_config(CONFIG_PATH)
    cfg = BacktestConfig(
        base_size=1.0,
        entry_regimes=[],
        periods_per_year=35040,
    )

    data_paths = {
        "layer2_dataset_csv": payload["data"]["layer2_dataset_csv"],
        "ofi_csv": payload["data"]["ofi_csv"],
        "regime_csv": payload["data"]["regime_csv"],
        "regime_column": payload["data"].get("regime_column", "regime_label"),
    }

    loaded = load_execution_dataset(**data_paths, execution_cfg=cfg)

    # 2. Siapkan fitur
    df = loaded.frame.copy()
    df = df.dropna(subset=["ofi", "close", "atr", "regime"])

    # EMA spread (momentum)
    df["ema2"] = df["close"].ewm(span=2, adjust=False).mean()
    df["momentum"] = (df["close"] - df["ema2"]) / df["close"]

    # OFI rank (persentil rolling 672 bar)
    df["ofi_rank"] = (
        df["ofi"]
        .shift(1)
        .rolling(window=672, min_periods=672)
        .rank(pct=True)
    )

    # Volatilitas ternormalisasi
    df["atr_norm"] = df["atr"] / df["close"]

    # Rezim sebagai dummy
    regime_dummies = pd.get_dummies(df["regime"], prefix="regime")
    df = pd.concat([df, regime_dummies], axis=1)

    # 3. Target: sinyal baseline
    df["target_long"] = (df["baseline_signal"] == 1).astype(int)
    df["target_short"] = (df["baseline_signal"] == -1).astype(int)

    # 4. Pilih fitur
    feature_cols = [
        "ofi_rank",
        "momentum",
        "atr_norm",
        "ofi",
    ] + [c for c in regime_dummies.columns]

    clean = df.dropna(subset=feature_cols + ["target_long", "target_short"])
    X = clean[feature_cols].astype(np.float64)
    y_long = clean["target_long"].astype(int)
    y_short = clean["target_short"].astype(int)

    print(f"Total sampel: {len(clean)}")
    print(f"Sinyal LONG: {y_long.sum()}")
    print(f"Sinyal SHORT: {y_short.sum()}")

    # 5. Regresi logistik terpisah untuk LONG dan SHORT
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    for label, y in [("LONG", y_long), ("SHORT", y_short)]:
        if y.sum() < 100:
            print(f"\n{label}: sinyal terlalu sedikit, skip")
            continue

        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        model.fit(X_scaled, y)

        print(f"\n=== {label} ===")
        print(f"Accuracy: {model.score(X_scaled, y):.4f}")
        print("Koefisien (fitur → pentingnya):")
        for name, coef in sorted(
            zip(feature_cols, model.coef_[0]), key=lambda x: -abs(x[1])
        ):
            print(f"  {name}: {coef:+.6f}")

        # Prediksi probabilitas
        proba = model.predict_proba(X_scaled)[:, 1]
        print(f"Probabilitas terprediksi: mean={proba.mean():.4f}, max={proba.max():.4f}")

if __name__ == "__main__":
    main()