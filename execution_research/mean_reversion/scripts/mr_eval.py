"""Full evaluation pipeline for mean reversion strategy."""

import json
import sys
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from execution_research.scripts.backtest import load_execution_dataset, slice_timeframe, BacktestConfig
from execution_research.mean_reversion.scripts.mr_backtest import run_mr_backtest
from execution_research.scripts.statistical_tests import bootstrap_sharpe_test, probabilistic_sharpe_ratio

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "mr_config.json"

def evaluate_one(args):
    frame, short_thresh, long_thresh, window, exit_bars, atr_k, base_size, regime_mult = args
    metrics = run_mr_backtest(
        frame, short_thresh, long_thresh, window, exit_bars, atr_k, base_size, regime_mult
    )
    return {
        "short_threshold": short_thresh,
        "long_threshold": long_thresh,
        "ofi_pct_window": window,
        "exit_bars": exit_bars,
        "atr_k": atr_k,
        **metrics
    }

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

    splits = config["splits"]
    train_df = slice_timeframe(loaded.frame, splits["train_start"], splits["train_end"])
    val_df = slice_timeframe(loaded.frame, splits["validation_start"], splits["validation_end"])
    test_df = slice_timeframe(loaded.frame, splits["test_start"], splits["test_end"])

    grid = config["grid"]
    combinations = list(product(
        grid["ofi_pct_window"], grid["short_threshold"], grid["long_threshold"],
        grid["exit_bars"], grid["atr_k"]
    ))

    print(f"Grid combinations: {len(combinations)}")

    # Train grid search
    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(evaluate_one, (train_df, s, l, w, e, k, 1.0, 0.25)) 
                   for w, s, l, e, k in combinations]
        for f in as_completed(futures):
            results.append(f.result())

    results_df = pd.DataFrame(results)
    top5 = results_df.nlargest(5, "calmar")
    
    print("\nTop 5 by Calmar (train):")
    print(top5[["short_threshold", "long_threshold", "ofi_pct_window", "exit_bars", "atr_k", "calmar", "sharpe"]].to_string())

    # Validation with PSR
    val_results = []
    for _, row in top5.iterrows():
        metrics = run_mr_backtest(val_df, row.short_threshold, row.long_threshold, 
                                  row.ofi_pct_window, row.exit_bars, row.atr_k, 1.0, 0.25)
        val_results.append({**row.to_dict(), **metrics})

    val_df_results = pd.DataFrame(val_results)
    best = val_df_results.nlargest(1, "sharpe").iloc[0]
    
    print(f"\nSelected parameters: short_thresh={best.short_threshold}, long_thresh={best.long_threshold}, "
          f"window={best.ofi_pct_window}, exit_bars={best.exit_bars}, atr_k={best.atr_k}")

    # Test evaluation
    test_metrics = run_mr_backtest(test_df, best.short_threshold, best.long_threshold,
                                   best.ofi_pct_window, best.exit_bars, best.atr_k, 1.0, 0.25)
    
    print(f"\nTest set metrics:")
    print(json.dumps(test_metrics, indent=2))

    # Save results
    out_path = Path(__file__).resolve().parents[1] / "results" / "mr_eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            "date_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "selected_parameters": {
                "short_threshold": float(best.short_threshold),
                "long_threshold": float(best.long_threshold),
                "ofi_pct_window": int(best.ofi_pct_window),
                "exit_bars": int(best.exit_bars),
                "atr_k": float(best.atr_k),
            },
            "test_metrics": test_metrics,
            "status": "PASS" if test_metrics.get("calmar", 0) > 0 else "FAIL"
        }, f, indent=2)

    print(f"\nResults saved: {out_path}")

if __name__ == "__main__":
    main()