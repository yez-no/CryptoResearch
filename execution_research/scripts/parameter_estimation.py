"""Parameter estimation pipeline for execution research.

This module runs the full training/validation procedure:
1) Grid search on training split (Calmar ranking)
2) Top-N selection
3) Validation PSR ranking
4) Stationary bootstrap on selected validation returns
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backtest import (
    BacktestConfig,
    BacktestParams,
    PROJECT_ROOT,
    _build_backtest_config_from_pipeline,
    _default_data_paths,
    _resolve_path,
    load_execution_config,
    load_execution_dataset,
    run_backtest,
    slice_timeframe,
)
from statistical_tests import bootstrap_sharpe_test, probabilistic_sharpe_ratio


LOGGER = logging.getLogger(__name__)
DEFAULT_EXECUTION_CONFIG = PROJECT_ROOT / "execution_research" / "config" / "execution_params.json"


def _finite_or_nan(value: Any) -> float:
    """Convert arbitrary numeric-like values into finite float or NaN."""
    try:
        x = float(value)
    except Exception:
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def _split_frame(frame: pd.DataFrame, start: str, end: str, split_name: str) -> pd.DataFrame:
    """Extract a strict UTC split and validate basic readiness."""
    out = slice_timeframe(frame, start=start, end=end)
    if out.empty:
        raise ValueError(f"{split_name} split is empty for range [{start}, {end}]")

    missing_ofi = int(out["ofi"].isna().sum()) if "ofi" in out.columns else len(out)
    if missing_ofi > 0:
        raise ValueError(
            f"{split_name} split has missing OFI values after join. "
            f"missing_rows={missing_ofi}, start={start}, end={end}"
        )

    if "regime" not in out.columns:
        raise ValueError(f"{split_name} split missing regime column")

    missing_regime = int(out["regime"].isna().sum())
    if missing_regime > 0:
        raise ValueError(
            f"{split_name} split has missing regime labels after as-of join. "
            f"missing_rows={missing_regime}, start={start}, end={end}"
        )

    return out


def _build_grid(grid_cfg: dict[str, Any]) -> list[BacktestParams]:
    """Build full parameter cartesian product with strict sanity checks."""
    p_long_values = [float(x) for x in grid_cfg.get("p_long", [])]
    p_short_values = [float(x) for x in grid_cfg.get("p_short", [])]
    window_values = [int(x) for x in grid_cfg.get("window_bars", [])]
    k_values = [float(x) for x in grid_cfg.get("atr_k", [])]

    if not p_long_values or not p_short_values or not window_values or not k_values:
        raise ValueError("Grid configuration is incomplete. Check p_long, p_short, window_bars, atr_k")

    params_list: list[BacktestParams] = []
    for p_long, p_short, window_bars, atr_k in itertools.product(
        p_long_values,
        p_short_values,
        window_values,
        k_values,
    ):
        if p_short >= p_long:
            continue
        params_list.append(
            BacktestParams(
                p_long=float(p_long),
                p_short=float(p_short),
                window_bars=int(window_bars),
                atr_k=float(atr_k),
            )
        )

    if not params_list:
        raise ValueError("Grid is empty after enforcing p_short < p_long")

    return params_list


def _evaluate_one(
    frame: pd.DataFrame,
    params: BacktestParams,
    cfg: BacktestConfig,
    split_name: str,
    regime_source: str,
) -> dict[str, Any]:
    """Run a single backtest and flatten metrics into one record."""
    result = run_backtest(
        frame=frame,
        params=params,
        config=cfg,
        equity_start=100000.0,
        regime_source=regime_source,
    )

    metrics = result.metrics
    row: dict[str, Any] = {
        "split": split_name,
        "p_long": params.p_long,
        "p_short": params.p_short,
        "window_bars": params.window_bars,
        "atr_k": params.atr_k,
        "calmar": _finite_or_nan(metrics.get("calmar")),
        "sharpe": _finite_or_nan(metrics.get("sharpe")),
        "max_drawdown_pct": _finite_or_nan(metrics.get("max_drawdown_pct")),
        "annual_return": _finite_or_nan(metrics.get("annual_return")),
        "trade_drop_pct": _finite_or_nan(metrics.get("trade_drop_pct")),
        "n_trades": int(metrics.get("n_trades", 0)),
        "n_bars": int(metrics.get("n_bars", 0)),
    }
    return row


def _evaluate_grid(
    frame: pd.DataFrame,
    params_list: list[BacktestParams],
    cfg: BacktestConfig,
    split_name: str,
    regime_source: str,
    n_jobs: int,
) -> list[dict[str, Any]]:
    """Evaluate parameter grid sequentially or with thread-level parallelism."""
    jobs = max(1, int(n_jobs))
    if jobs == 1:
        return [
            _evaluate_one(frame=frame, params=p, cfg=cfg, split_name=split_name, regime_source=regime_source)
            for p in params_list
        ]

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        fut_map = {
            executor.submit(
                _evaluate_one,
                frame,
                p,
                cfg,
                split_name,
                regime_source,
            ): p
            for p in params_list
        }
        for fut in as_completed(fut_map):
            out.append(fut.result())

    return out


def _row_key(row: pd.Series) -> tuple[float, float, int, float]:
    """Create deterministic key for mapping rows back to params."""
    return (
        float(row["p_long"]),
        float(row["p_short"]),
        int(row["window_bars"]),
        float(row["atr_k"]),
    )


def run_parameter_estimation(config_path: Path) -> dict[str, Any]:
    """Execute full training/validation parameter estimation and write artifacts."""
    payload = load_execution_config(config_path)
    cfg = _build_backtest_config_from_pipeline(payload)
    data_paths = _default_data_paths(payload)
    splits = payload.get("splits", {})
    grid_cfg = payload.get("grid", {})
    stats_cfg = payload.get("statistical_tests", {})
    outputs_cfg = payload.get("outputs", {})

    grid_summary_path = _resolve_path(
        outputs_cfg.get("grid_search_summary_csv", "results/grid_search_summary.csv")
    )
    best_params_path = _resolve_path(outputs_cfg.get("best_params_json", "results/best_params.json"))
    selected_validation_bars_path = _resolve_path(
        outputs_cfg.get("selected_validation_bars_csv", "results/selected_validation_bars.csv")
    )

    if grid_summary_path is None or best_params_path is None or selected_validation_bars_path is None:
        raise ValueError("Output path resolution failed for parameter estimation")

    loaded = load_execution_dataset(
        layer2_dataset_csv=data_paths["layer2_dataset_csv"],
        ofi_csv=data_paths["ofi_csv"],
        baseline_csv=data_paths["baseline_csv"],
        regime_csv=data_paths["regime_csv"],
        regime_column=data_paths["regime_column"],
        execution_cfg=cfg,
        require_baseline=True,
    )

    train_frame = _split_frame(
        frame=loaded.frame,
        start=str(splits["train_start"]),
        end=str(splits["train_end"]),
        split_name="train",
    )
    validation_frame = _split_frame(
        frame=loaded.frame,
        start=str(splits["validation_start"]),
        end=str(splits["validation_end"]),
        split_name="validation",
    )

    params_list = _build_grid(grid_cfg)
    expected_total = int(len(params_list))

    n_jobs = int(grid_cfg.get("n_jobs", 1))
    LOGGER.info("Running train grid search with %s combinations using n_jobs=%s", expected_total, n_jobs)
    train_rows = _evaluate_grid(
        frame=train_frame,
        params_list=params_list,
        cfg=cfg,
        split_name="train",
        regime_source=loaded.regime_source,
        n_jobs=n_jobs,
    )

    train_df = pd.DataFrame(train_rows)
    if len(train_df) != expected_total:
        raise RuntimeError(
            "Train grid result count mismatch. "
            f"expected={expected_total}, actual={len(train_df)}"
        )

    train_df["calmar_rank"] = (
        train_df["calmar"]
        .rank(method="first", ascending=False)
        .astype("Int64")
    )

    train_sorted = train_df.sort_values(
        ["calmar", "sharpe", "max_drawdown_pct"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    top_n = int(grid_cfg.get("top_n_train", 5))
    top_n = max(1, min(top_n, len(train_sorted)))
    top_train = train_sorted.head(top_n).copy()

    benchmark_sharpe = float(stats_cfg.get("benchmark_sharpe", 0.25))

    validation_rows: list[dict[str, Any]] = []
    for _, row in top_train.iterrows():
        params = BacktestParams(
            p_long=float(row["p_long"]),
            p_short=float(row["p_short"]),
            window_bars=int(row["window_bars"]),
            atr_k=float(row["atr_k"]),
        )
        bt = run_backtest(
            frame=validation_frame,
            params=params,
            config=cfg,
            equity_start=100000.0,
            regime_source=loaded.regime_source,
        )
        psr = probabilistic_sharpe_ratio(
            returns=bt.bars["strategy_return"],
            benchmark_sharpe_annual=benchmark_sharpe,
            periods_per_year=cfg.periods_per_year,
        )

        validation_rows.append(
            {
                "p_long": params.p_long,
                "p_short": params.p_short,
                "window_bars": params.window_bars,
                "atr_k": params.atr_k,
                "validation_psr": _finite_or_nan(psr.get("psr")),
                "validation_psr_z": _finite_or_nan(psr.get("z_score")),
                "validation_sharpe": _finite_or_nan(bt.metrics.get("sharpe")),
                "validation_calmar": _finite_or_nan(bt.metrics.get("calmar")),
                "validation_mdd_pct": _finite_or_nan(bt.metrics.get("max_drawdown_pct")),
                "validation_n_trades": int(bt.metrics.get("n_trades", 0)),
            }
        )

    val_df = pd.DataFrame(validation_rows)
    if val_df.empty:
        raise RuntimeError("Validation result is empty after top-N filtering")

    selected_val = val_df.sort_values(
        ["validation_psr", "validation_sharpe", "validation_calmar"],
        ascending=[False, False, False],
        na_position="last",
    ).iloc[0]

    selected_params = BacktestParams(
        p_long=float(selected_val["p_long"]),
        p_short=float(selected_val["p_short"]),
        window_bars=int(selected_val["window_bars"]),
        atr_k=float(selected_val["atr_k"]),
    )

    selected_validation_bt = run_backtest(
        frame=validation_frame,
        params=selected_params,
        config=cfg,
        equity_start=100000.0,
        regime_source=loaded.regime_source,
    )

    bootstrap = bootstrap_sharpe_test(
        returns=selected_validation_bt.bars["strategy_return"],
        periods_per_year=cfg.periods_per_year,
        n_bootstrap=int(stats_cfg.get("bootstrap_iterations", 2000)),
        block_size=int(stats_cfg.get("bootstrap_block_size", 16)),
        null_sharpe_annual=0.0,
        random_seed=int(stats_cfg.get("random_seed", 42)),
    )

    # Attach validation metrics to full train summary for all 500 combinations.
    merged = train_df.copy()
    merged["validation_psr"] = np.nan
    merged["validation_psr_z"] = np.nan
    merged["validation_sharpe"] = np.nan
    merged["validation_calmar"] = np.nan
    merged["validation_mdd_pct"] = np.nan
    merged["validation_n_trades"] = np.nan

    if not val_df.empty:
        lookup = {
            (float(r["p_long"]), float(r["p_short"]), int(r["window_bars"]), float(r["atr_k"])): r
            for _, r in val_df.iterrows()
        }
        for i, row in merged.iterrows():
            k = _row_key(row)
            if k in lookup:
                src = lookup[k]
                merged.at[i, "validation_psr"] = src["validation_psr"]
                merged.at[i, "validation_psr_z"] = src["validation_psr_z"]
                merged.at[i, "validation_sharpe"] = src["validation_sharpe"]
                merged.at[i, "validation_calmar"] = src["validation_calmar"]
                merged.at[i, "validation_mdd_pct"] = src["validation_mdd_pct"]
                merged.at[i, "validation_n_trades"] = src["validation_n_trades"]

    merged = merged.sort_values(
        ["calmar", "sharpe", "max_drawdown_pct"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    grid_summary_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(grid_summary_path, index=False)

    selected_validation_bars_path.parent.mkdir(parents=True, exist_ok=True)
    selected_validation_bt.bars.to_csv(selected_validation_bars_path, index=False)

    best_payload = {
        "date_run_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "selection_method": {
            "train_ranking": "calmar_desc",
            "validation_selection": "psr_desc",
            "benchmark_sharpe_annual": benchmark_sharpe,
            "top_n_from_train": top_n,
            "grid_total_combinations": expected_total,
        },
        "selected_parameters": {
            "p_long": selected_params.p_long,
            "p_short": selected_params.p_short,
            "window_bars": selected_params.window_bars,
            "atr_k": selected_params.atr_k,
        },
        "selected_validation_metrics": selected_validation_bt.metrics,
        "selected_validation_psr": {
            "psr": _finite_or_nan(selected_val["validation_psr"]),
            "z_score": _finite_or_nan(selected_val["validation_psr_z"]),
        },
        "validation_bootstrap_sharpe_h0_leq_0": bootstrap,
        "regime_source": loaded.regime_source,
        "artifacts": {
            "grid_search_summary_csv": str(grid_summary_path),
            "selected_validation_bars_csv": str(selected_validation_bars_path),
        },
    }

    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    with best_params_path.open("w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)

    return best_payload


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execution research parameter estimation")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXECUTION_CONFIG))
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    summary = run_parameter_estimation(config_path=Path(args.config))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
