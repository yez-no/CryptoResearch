"""Backtest sistem gabungan: baseline + mean reversion + sizing L1×L2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"

SIGNAL_FILE = EXECUTION_ROOT / "results" / "daily_execution_signals.csv"
OUTPUT_JSON = EXECUTION_ROOT / "results" / "combined_system_backtest.json"
OUTPUT_SUMMARY = EXECUTION_ROOT / "results" / "combined_system_backtest_summary.md"

PERIODS_PER_YEAR = 35040
EQUITY_START = 100_000.0


def max_drawdown_pct(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(-drawdown.min() * 100.0)


def annualized_return(equity: pd.Series) -> float:
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    n = len(equity)
    if start <= 0 or end <= 0 or n <= 1:
        return float("nan")
    years = n / PERIODS_PER_YEAR
    return float((end / start) ** (1.0 / years) - 1.0)


def annualized_sharpe(returns: pd.Series) -> float:
    ret = returns.dropna()
    if ret.empty or ret.std() == 0:
        return float("nan")
    return float(ret.mean() / ret.std() * np.sqrt(PERIODS_PER_YEAR))


def count_trades(df: pd.DataFrame) -> int:
    """Hitung jumlah perubahan posisi (entry baru atau flip)."""
    changes = df["final_size"].diff().fillna(0) != 0
    return int(changes.sum())


def main():
    if not SIGNAL_FILE.exists():
        print(f"File sinyal tidak ditemukan: {SIGNAL_FILE}")
        return

    # 1. Baca sinyal
    df = pd.read_csv(SIGNAL_FILE, parse_dates=["timestamp"])
    print(f"Total baris: {len(df)}")
    print(f"Rentang: {df['timestamp'].min()} s/d {df['timestamp'].max()}")

    # 2. Filter hanya test set (2025-2026)
    test = df[(df["timestamp"] >= "2025-01-01") & (df["timestamp"] <= "2026-04-13")].copy()
    if test.empty:
        print("Tidak ada data di test set.")
        return
    print(f"Test set baris: {len(test)}")

    # 3. Hitung P&L bar-by-bar
    # Asumsi: harga close tidak tersedia di sinyal gabungan, jadi kita tidak bisa hitung P&L.
    # Solusi: kita perlu merge dengan data harga dari layer2 dataset.
    # Untuk sekarang, kita akan menghitung dari perubahan posisi × return harga.
    
    layer2_path = PROJECT_ROOT / "results" / "test3_layer2_dataset.csv"
    if not layer2_path.exists():
        print("File layer2 tidak ditemukan untuk menghitung harga.")
        return
    
    prices = pd.read_csv(layer2_path, parse_dates=["timestamp"])[["timestamp", "close"]]
    test = test.merge(prices, on="timestamp", how="left")
    
    # Hitung return bar
    test["close_prev"] = test["close"].shift(1)    
    # P&L = posisi sebelumnya × return bar ini
    test["position_prev"] = test["final_size"].shift(1).fillna(0)
    test["pnl_bar"] = test["position_prev"] * (test["close"] - test["close_prev"])
    
    # Equity curve
    test["equity"] = EQUITY_START + test["pnl_bar"].cumsum()
    
    # Strategy return
    test["strategy_return"] = test["pnl_bar"] / test["equity"].shift(1).fillna(EQUITY_START)
    
    # 4. Metrik
    n_trades = count_trades(test)
    mdd = max_drawdown_pct(test["equity"])
    ann_ret = annualized_return(test["equity"])
    sharpe = annualized_sharpe(test["strategy_return"])
    
    calmar = float("nan")
    if mdd > 0 and not np.isnan(ann_ret):
        calmar = ann_ret / (mdd / 100.0)
    
    equity_end = float(test["equity"].iloc[-1])
    
    metrics = {
        "n_bars": len(test),
        "n_trades": n_trades,
        "annual_return": ann_ret,
        "sharpe": sharpe,
        "max_drawdown_pct": mdd,
        "calmar": calmar,
        "equity_start": EQUITY_START,
        "equity_end": equity_end,
    }

    print("\n=== Hasil Backtest Sistem Gabungan (Test Set 2025-2026) ===")
    print(json.dumps(metrics, indent=2))

    # 5. Simpan ke JSON
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nHasil disimpan ke: {OUTPUT_JSON}")

    # 6. Simpan summary markdown
    summary = f"""# Combined System Backtest Summary

- Date: {pd.Timestamp.now(tz='UTC').isoformat()}
- Test period: 2025-01-01 to 2026-04-13
- Bars: {metrics['n_bars']}
- Trades: {metrics['n_trades']}

## Metrics

| Metric | Value |
|--------|-------|
| Annual Return | {metrics['annual_return']:.4%} |
| Sharpe (annualized) | {metrics['sharpe']:.4f} |
| Max Drawdown | {metrics['max_drawdown_pct']:.2f}% |
| Calmar Ratio | {metrics['calmar']:.4f} |
| Equity Start | ${metrics['equity_start']:,.0f} |
| Equity End | ${metrics['equity_end']:,.0f} |
"""
    
    with open(OUTPUT_SUMMARY, "w") as f:
        f.write(summary)
    print(f"Summary disimpan ke: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()