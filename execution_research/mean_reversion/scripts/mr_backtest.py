"""Mean reversion backtest engine for quiet_ranging regime."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import (
    load_execution_dataset,
    slice_timeframe,
    BacktestConfig,
    BacktestParams,
)

def run_mr_backtest(
    frame: pd.DataFrame,
    short_threshold: float,
    long_threshold: float,
    ofi_pct_window: int,
    exit_bars: int,
    atr_k: float,
    base_size: float = 1.0,
    regime_multiplier: float = 0.25,
    equity_start: float = 100_000.0,
) -> dict[str, Any]:
    """Run mean reversion backtest in quiet_ranging."""
    
    df = frame.copy().sort_values("timestamp").reset_index(drop=True)
    df = df[df["regime"] == "quiet_ranging"].copy()
    
    # OFI rolling percentile
    df["ofi_pct"] = df["ofi"].shift(1).rolling(int(ofi_pct_window), min_periods=int(ofi_pct_window)).rank(pct=True)
    df = df.dropna(subset=["ofi_pct"]).reset_index(drop=True)
    
    n = len(df)
    close = df["close"].to_numpy(dtype=np.float64)
    atr = df["atr"].to_numpy(dtype=np.float64)
    ofi_pct = df["ofi_pct"].to_numpy(dtype=np.float64)
    
    position = 0.0
    entry_price = 0.0
    exit_counter = 0
    stop_price = 0.0
    equity = equity_start
    trade_count = 0
    
    equity_arr = np.zeros(n)
    position_arr = np.zeros(n)
    entry_signal_arr = np.zeros(n)
    
    for i in range(n):
        # Exit logic
        if position != 0.0:
            exit_counter += 1
            hit_stop = (position > 0 and close[i] <= stop_price) or (position < 0 and close[i] >= stop_price)
            hit_exit_bars = exit_counter >= exit_bars
            
            if hit_stop or hit_exit_bars:
                pnl = position * (close[i] - entry_price)
                equity += pnl
                position = 0.0
                exit_counter = 0
                stop_price = 0.0
        
        # Entry logic
        if position == 0.0:
            if ofi_pct[i] > short_threshold:
                position = -base_size * regime_multiplier
                entry_price = close[i]
                stop_price = entry_price + atr_k * atr[i]
                exit_counter = 0
                entry_signal_arr[i] = -1
                trade_count += 1
            elif ofi_pct[i] < long_threshold:
                position = base_size * regime_multiplier
                entry_price = close[i]
                stop_price = entry_price - atr_k * atr[i]
                exit_counter = 0
                entry_signal_arr[i] = 1
                trade_count += 1
        
        equity_arr[i] = equity + position * (close[i] - entry_price)
        position_arr[i] = position
    
    # Mark to market akhir
    if position != 0.0:
        equity += position * (close[-1] - entry_price)
    
    # Metrik
    returns = pd.Series(np.diff(equity_arr, prepend=equity_start)) / equity_start
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    
    mdd = (pd.Series(equity_arr).cummax() - pd.Series(equity_arr)).max() / equity_start
    ann_return = (equity / equity_start) ** (35040 / n) - 1 if n > 0 else 0
    sharpe = returns.mean() / returns.std() * np.sqrt(35040) if returns.std() > 0 else 0
    
    return {
        "n_bars": n,
        "n_trades": trade_count,
        "equity_end": equity,
        "max_drawdown_pct": mdd * 100,
        "annual_return": ann_return,
        "sharpe": sharpe,
        "calmar": ann_return / (mdd / 100) if mdd > 0 else 0,
    }