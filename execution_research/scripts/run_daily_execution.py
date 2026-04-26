"""Integrated daily execution pipeline combining baseline + mean reversion signals."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

# Path ke semua artefak yang sudah dikunci
BASELINE_PATH = PROJECT_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"
OFI_PATH = EXECUTION_ROOT / "data" / "ofi_15min_2021-01-01_2026-04-13.csv"
REGIME_PATH = EXECUTION_ROOT / "inputs" / "hmm" / "hmm_regime_history.csv"
LAYER2_PATH = PROJECT_ROOT / "results" / "test3_layer2_dataset.csv"
MR_LOCK_PATH = EXECUTION_ROOT / "locks" / "mr_quiet_ranging_lock.json"

# Output
SIGNAL_OUTPUT = EXECUTION_ROOT / "results" / "daily_execution_signals.csv"
SUMMARY_OUTPUT = EXECUTION_ROOT / "results" / "daily_execution_summary.json"

# Parameter dari mean reversion lock
with open(MR_LOCK_PATH, 'r') as f:
    MR_PARAMS = json.load(f)["selected_parameters"]


def load_data():
    """Muat semua data dengan as-of backward join."""
    baseline = pd.read_csv(BASELINE_PATH, parse_dates=["timestamp"])
    ofi = pd.read_csv(OFI_PATH, parse_dates=["timestamp"])
    regime = pd.read_csv(REGIME_PATH, parse_dates=["timestamp"])
    layer2 = pd.read_csv(LAYER2_PATH, parse_dates=["timestamp"])

    # Gabung baseline dengan layer2, OFI, regime
    merged = baseline.merge(layer2, on="timestamp", how="left")
    merged = merged.merge(ofi, on="timestamp", how="left")

    # As-of backward join dengan regime
    regime_sorted = regime.sort_values("timestamp")[["timestamp", "regime_label"]]
    merged = pd.merge_asof(
        merged.sort_values("timestamp"),
        regime_sorted,
        on="timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    return merged


def mean_reversion_signal(df: pd.DataFrame) -> pd.Series:
    """Hitung sinyal mean reversion hanya di quiet_ranging."""
    signal = pd.Series(0, index=df.index, dtype=int)

    # Filter quiet_ranging
    mask_ranging = df["regime_label"] == "quiet_ranging"

    # OFI rolling percentile
    ofi_pct = (
        df["ofi"]
        .shift(1)
        .rolling(int(MR_PARAMS["ofi_pct_window"]), min_periods=int(MR_PARAMS["ofi_pct_window"]))
        .rank(pct=True)
    )

    # Sinyal
    signal[mask_ranging & (ofi_pct > MR_PARAMS["short_threshold"])] = -1
    signal[mask_ranging & (ofi_pct < MR_PARAMS["long_threshold"])] = 1

    return signal


def main():
    LOGGER.info("Loading integrated execution data...")
    df = load_data()

    # Sinyal baseline (sudah ada di kolom 'signal')
    baseline_signal = df["signal"].fillna(0).astype(int)

    # Sinyal mean reversion
    mr_signal = mean_reversion_signal(df)

    # Gabungkan sinyal: prioritas ke baseline jika ada konflik
    combined_signal = baseline_signal.copy()
    # Mean reversion hanya diambil jika baseline tidak memberikan sinyal
    mask_no_baseline = (combined_signal == 0) & (mr_signal != 0)
    combined_signal[mask_no_baseline] = mr_signal[mask_no_baseline]

    # Sizing multiplier L1×L2
    l1 = df["l1_size_multiplier"].fillna(1.0)
    l2 = df["l2_size_multiplier"].fillna(1.0)

    # Regime multiplier
    def regime_multiplier(regime_label):
        return {
            "quiet_trending": 1.0,
            "volatile_trending": 0.75,
            "quiet_ranging": 0.25,
            "volatile_choppy": 0.0,
        }.get(str(regime_label), 0.0)

    m_regime = df["regime_label"].apply(regime_multiplier)

    # Ukuran posisi akhir
    base_size = 1.0
    final_size = combined_signal * base_size * l1 * l2 * m_regime

    # Exit di volatile_choppy
    mask_exit = df["regime_label"] == "volatile_choppy"
    final_size[mask_exit] = 0.0

    # Buat output DataFrame
    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "baseline_signal": baseline_signal,
        "mr_signal": mr_signal,
        "combined_signal": combined_signal,
        "regime": df["regime_label"],
        "l1_multiplier": l1,
        "l2_multiplier": l2,
        "regime_multiplier": m_regime,
        "final_size": final_size,
    })

    # Simpan
    SIGNAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SIGNAL_OUTPUT, index=False)
    LOGGER.info("Signals saved to %s", SIGNAL_OUTPUT)

    # Ringkasan
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_bars": len(out),
        "combined_signals": {
            "long": int((out["combined_signal"] == 1).sum()),
            "short": int((out["combined_signal"] == -1).sum()),
            "total": int((out["combined_signal"] != 0).sum()),
        },
        "source_breakdown": {
            "from_baseline": int((out["baseline_signal"] != 0).sum()),
            "from_mean_reversion": int((out["mr_signal"] != 0).sum()),
            "conflicts": int(((out["baseline_signal"] != 0) & (out["mr_signal"] != 0) & (out["baseline_signal"] + out["mr_signal"] == 0)).sum()),
        },
        "regime_distribution": out["regime"].value_counts().to_dict(),
        "artifacts": {
            "signals_csv": str(SIGNAL_OUTPUT),
            "summary_json": str(SUMMARY_OUTPUT),
        },
    }

    with open(SUMMARY_OUTPUT, "w") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info("Summary saved to %s", SUMMARY_OUTPUT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()