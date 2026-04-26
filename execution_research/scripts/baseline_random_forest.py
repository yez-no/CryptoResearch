"""Investigate baseline entry rules using Random Forest feature importance."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import export_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import (
    load_execution_dataset,
    slice_timeframe,
    BacktestConfig,
)

CONFIG_PATH = EXECUTION_ROOT / "config" / "execution_params.json"

# Kolom yang akan digunakan sebagai fitur
FEATURE_COLS = ["ofi", "momentum", "atr_norm", "regime_quiet_trending", "regime_volatile_trending", "regime_quiet_ranging", "regime_volatile_choppy"]

def main():
    # 1. Muat dataset
    payload = json.loads(CONFIG_PATH.read_text())
    cfg = BacktestConfig(entry_regimes=[], periods_per_year=35040)

    data_paths = {
        "layer2_dataset_csv": payload["data"]["layer2_dataset_csv"],
        "ofi_csv": payload["data"]["ofi_csv"],
        "regime_csv": payload["data"]["regime_csv"],
        "regime_column": payload["data"].get("regime_column", "regime_label"),
    }

    loaded = load_execution_dataset(**data_paths, execution_cfg=cfg)
    test_start = payload["splits"]["test_start"]
    test_end = payload["splits"]["test_end"]
    df = slice_timeframe(loaded.frame, start=test_start, end=test_end).copy()

    # 2. Bangun fitur
    df["ema2"] = df["close"].ewm(span=2, adjust=False).mean()
    df["momentum"] = (df["close"] - df["ema2"]) / df["close"]
    df["ofi"] = df["ofi"] / df["close"]
    df["atr_norm"] = df["atr"] / df["close"]

    # Rezim sebagai dummy
    regime_dummies = pd.get_dummies(df["regime"], prefix="regime")
    for col in FEATURE_COLS:
        if col.startswith("regime_") and col not in regime_dummies.columns:
            regime_dummies[col] = False
    df = pd.concat([df, regime_dummies], axis=1)

    # 3. Target: sinyal baseline (1 = LONG, -1 = SHORT, 0 = tidak ada sinyal)
    df["target"] = 0
    df.loc[df["baseline_signal"] == 1, "target"] = 1
    df.loc[df["baseline_signal"] == -1, "target"] = -1

    # 4. Filter bar yang ada sinyal baseline saja (untuk mempelajari kapan baseline entry)
    signal_bars = df[df["target"] != 0].dropna(subset=FEATURE_COLS).copy()
    X = signal_bars[FEATURE_COLS].astype(np.float64)
    y = signal_bars["target"].astype(int)

    print(f"Total bar baseline dengan sinyal: {len(signal_bars)}")
    print(f"  LONG: {(y == 1).sum()}")
    print(f"  SHORT: {(y == -1).sum()}")

    # 5. Latih Random Forest dengan pohon terbatas agar mudah diinterpretasi
    rf = RandomForestClassifier(
        n_estimators=10,
        max_depth=4,
        random_state=42,
        class_weight="balanced",
        n_jobs=8,
    )
    rf.fit(X, y)

    # 6. Feature importance
    print("\n=== Feature Importance ===")
    for name, imp in sorted(zip(FEATURE_COLS, rf.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name}: {imp:.4f}")

    # 7. Cetak satu decision tree pertama sebagai contoh aturan
    print("\n=== Contoh Decision Tree Pertama ===")
    first_tree = rf.estimators_[0]
    tree_rules = export_text(first_tree, feature_names=FEATURE_COLS)
    print(tree_rules[:2000])  # potong kalau terlalu panjang

    # 8. Simpan juga prediksi di test set untuk analisis lebih lanjut
    df_all = df.dropna(subset=FEATURE_COLS)
    X_all = df_all[FEATURE_COLS].astype(np.float64)
    df_all["rf_predicted"] = rf.predict(X_all)

    out_path = EXECUTION_ROOT / "results" / "rf_predictions.csv"
    df_all[["timestamp", "target", "rf_predicted", "regime"] + FEATURE_COLS].to_csv(out_path, index=False)
    print(f"\nPrediksi disimpan di: {out_path}")

if __name__ == "__main__":
    main()