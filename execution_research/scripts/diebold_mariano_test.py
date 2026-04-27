"""Diebold-Mariano test: compare live paper trading P&L vs backtest P&L."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"

# File input
LIVE_LOG = EXECUTION_ROOT / "results" / "paper_trades_log.csv"
BACKTEST_SIGNALS = EXECUTION_ROOT / "results" / "daily_execution_signals.csv"
OUTPUT = EXECUTION_ROOT / "results" / "dm_test_result.json"

# Fungsi Diebold-Mariano
def dm_test(err1, err2, h=1, alternative="two_sided"):
    """
    Diebold-Mariano test (1995).
    H0: E[loss(e1)] = E[loss(e2)]
    err1, err2: array error dari dua model
    """
    loss_diff = err1**2 - err2**2
    n = len(loss_diff)
    mean_loss = np.mean(loss_diff)
    
    # HAC variance (Newey-West) dengan lag h
    gamma0 = np.var(loss_diff, ddof=1)
    gamma1 = np.cov(loss_diff[:-1], loss_diff[1:])[0, 1] if n > 1 else 0
    var_hac = gamma0 + 2 * gamma1 / n
    
    if var_hac <= 0:
        return {"statistic": np.nan, "pvalue": np.nan}
    
    dm_stat = np.sqrt(n) * mean_loss / np.sqrt(var_hac)
    
    if alternative == "two_sided":
        pvalue = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    elif alternative == "greater":
        pvalue = 1 - stats.norm.cdf(dm_stat)
    else:
        pvalue = stats.norm.cdf(dm_stat)
    
    return {"statistic": float(dm_stat), "pvalue": float(pvalue)}

def main():
    if not LIVE_LOG.exists():
        print(f"File log live belum tersedia: {LIVE_LOG}")
        return
    
    if not BACKTEST_SIGNALS.exists():
        print(f"File sinyal backtest belum tersedia: {BACKTEST_SIGNALS}")
        return

    # Baca data
    live = pd.read_csv(LIVE_LOG)
    backtest = pd.read_csv(BACKTEST_SIGNALS)
    
    if live.empty:
        print("Log live kosong. Belum ada data paper trading.")
        return

    print(f"Live trades: {len(live)}")
    print(f"Backtest bars: {len(backtest)}")

    # Hitung P&L live dari log simulasi
    live["pnl"] = live["executed_delta"] * live["fill_price"]
    
    # Cocokkan timestamp dengan backtest untuk mendapatkan P&L bar yang sesuai
    # Untuk sederhana, kita bandingkan distribusi return
    live_returns = live["pnl"].dropna().values
    
    # Ambil bar backtest yang memiliki sinyal (combined_signal != 0)
    bt_signals = backtest[backtest["combined_signal"] != 0]
    
    # Kalau jumlah data tidak seimbang, pakai panjang minimum
    min_len = min(len(live_returns), len(bt_signals))
    if min_len < 30:
        print(f"Data terlalu sedikit untuk DM test (n={min_len}). Butuh minimal 30.")
        return
    
    # Gunakan data terbaru saja (match panjang)
    live_returns = live_returns[-min_len:]
    
    # Backtest return: kita aproksimasi dengan perubahan final_size × harga
    # Karena kita tidak menyimpan harga di sinyal, kita pakai size sebagai proksi
    bt_returns = bt_signals["final_size"].diff().fillna(0).values[-min_len:]
    
    # Normalisasi agar skala setara
    live_returns = live_returns / np.std(live_returns) if np.std(live_returns) > 0 else live_returns
    bt_returns = bt_returns / np.std(bt_returns) if np.std(bt_returns) > 0 else bt_returns

    # Diebold-Mariano test
    result = dm_test(live_returns, bt_returns)

    # Kesimpulan
    alpha = 0.10
    if not np.isnan(result["pvalue"]):
        if result["pvalue"] > alpha:
            verdict = "PASS - Live P&L setara dengan backtest"
        else:
            verdict = "FAIL - Live P&L berbeda signifikan dari backtest"
    else:
        verdict = "TIDAK CUKUP DATA"

    out = {
        "test": "Diebold-Mariano",
        "date_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "n_live": len(live),
        "n_samples": min_len,
        "dm_statistic": result["statistic"],
        "pvalue": result["pvalue"],
        "alpha": alpha,
        "verdict": verdict,
        "interpretation": (
            "Jika p > 0.10, live dan backtest tidak berbeda signifikan → paper trading valid."
            if result["pvalue"] > alpha else
            "Live berbeda signifikan dari backtest → periksa slippage, latency, atau kesalahan data."
        )
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()