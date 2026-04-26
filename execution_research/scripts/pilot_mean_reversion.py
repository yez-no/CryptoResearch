"""Pilot study: mean reversion signal in quiet_ranging regime."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import load_execution_dataset, BacktestConfig

CONFIG_PATH = EXECUTION_ROOT / "config" / "execution_params.json"

def stationary_bootstrap(data, n_bootstrap, block_size, random_seed=42):
    """Politis & Romano (1994) stationary bootstrap."""
    rng = np.random.default_rng(random_seed)
    n = len(data)
    results = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        sample = np.zeros(n)
        i = 0
        while i < n:
            block_len = rng.geometric(1.0 / block_size)
            start = rng.integers(0, n)
            for j in range(block_len):
                if i >= n:
                    break
                sample[i] = data[(start + j) % n]
                i += 1
        results[b] = np.mean(sample)
    return results

def main():
    payload = json.loads(CONFIG_PATH.read_text())
    cfg = BacktestConfig(entry_regimes=[], periods_per_year=35040)

    loaded = load_execution_dataset(
        layer2_dataset_csv=payload["data"]["layer2_dataset_csv"],
        ofi_csv=payload["data"]["ofi_csv"],
        regime_csv=payload["data"]["regime_csv"],
        regime_column=payload["data"].get("regime_column", "regime_label"),
        execution_cfg=cfg,
    )

    df = loaded.frame.dropna(subset=["ofi", "close", "regime"]).copy()
    df["forward_return_6"] = df["close"].shift(-6) / df["close"] - 1.0

    # Filter only quiet_ranging
    ranging = df[df["regime"] == "quiet_ranging"].copy()
    print(f"Total bar quiet_ranging: {len(ranging)}")

    # OFI rolling percentile (672 bar)
    ranging["ofi_pct"] = ranging["ofi"].shift(1).rolling(672, min_periods=672).rank(pct=True)

    valid = ranging.dropna(subset=["ofi_pct", "forward_return_6"])
    print(f"Bar valid (setelah rolling window): {len(valid)}")

    # Signal: SHORT when OFI > P90, LONG when OFI < P10
    short_signal = valid["ofi_pct"] > 0.90
    long_signal = valid["ofi_pct"] < 0.10

    # Return dari short = -forward_return (karena kita short, profit saat harga turun)
    short_returns = -valid.loc[short_signal, "forward_return_6"].values
    long_returns = valid.loc[long_signal, "forward_return_6"].values

    print(f"\nSHORT signals (OFI > P90): {len(short_returns)}")
    print(f"  Mean return: {np.mean(short_returns):.6f}")
    print(f"  Median return: {np.median(short_returns):.6f}")

    print(f"\nLONG signals (OFI < P10): {len(long_returns)}")
    print(f"  Mean return: {np.mean(long_returns):.6f}")
    print(f"  Median return: {np.median(long_returns):.6f}")

    # Combined signal (both directions)
    all_returns = np.concatenate([short_returns, long_returns])
    # Semua return sudah bertanda positif jika sinyal benar
    print(f"\nCombined signals: {len(all_returns)}")
    print(f"  Mean return: {np.mean(all_returns):.6f}")
    print(f"  Median return: {np.median(all_returns):.6f}")
    print(f"  Hit rate (return > 0): {np.mean(all_returns > 0):.4f}")
    print(f"  T-test p-value (H0: mu <= 0): {stats.ttest_1samp(all_returns, 0, alternative='greater').pvalue:.4f}")

    # Bootstrap test for H0: mu <= 0
    if len(all_returns) >= 30:
        boot_means = stationary_bootstrap(all_returns, n_bootstrap=2000, block_size=16)
        p_value_boot = np.mean(boot_means <= 0)
        print(f"  Bootstrap p-value (H0: mu <= 0): {p_value_boot:.4f}")
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        print(f"  Bootstrap 95% CI: [{ci_low:.6f}, {ci_high:.6f}]")

        # Simpan hasil
        out = {
            "test": "Pilot Study - Mean Reversion in quiet_ranging",
            "date_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "n_signals": int(len(all_returns)),
            "mean_return": float(np.mean(all_returns)),
            "median_return": float(np.median(all_returns)),
            "hit_rate": float(np.mean(all_returns > 0)),
            "t_test_pvalue": float(stats.ttest_1samp(all_returns, 0, alternative='greater').pvalue),
            "bootstrap_pvalue_h0_mu_leq_0": float(p_value_boot),
            "bootstrap_ci_95": [float(ci_low), float(ci_high)],
            "verdict": "PASS" if p_value_boot < 0.05 else "FAIL"
        }

        out_path = EXECUTION_ROOT / "results" / "mean_reversion_pilot.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nHasil disimpan di: {out_path}")
    else:
        print("\nSinyal terlalu sedikit untuk uji signifikan.")

if __name__ == "__main__":
    main()