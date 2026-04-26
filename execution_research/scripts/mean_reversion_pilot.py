"""Pilot study for quiet-ranging OFI mean reversion (separate from main system)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backtest import (
    PROJECT_ROOT,
    _build_backtest_config_from_pipeline,
    _default_data_paths,
    _resolve_path,
    load_execution_config,
    load_execution_dataset,
)
from statistical_tests import stationary_bootstrap_indices


LOGGER = logging.getLogger(__name__)
DEFAULT_EXECUTION_CONFIG = PROJECT_ROOT / "execution_research" / "config" / "execution_params.json"


def _rolling_quantile(signal: pd.Series, window: int, q: float) -> pd.Series:
    """Compute lagged rolling quantile to avoid look-ahead in thresholding."""
    if window < 2:
        raise ValueError("rolling window must be >= 2")
    if not (0.0 < q < 1.0):
        raise ValueError("quantile must be in (0, 1)")
    return signal.shift(1).rolling(window=window, min_periods=window).quantile(q)


def _bootstrap_mean_test(
    samples: np.ndarray,
    n_bootstrap: int,
    block_size: int,
    seed: int,
) -> dict[str, Any]:
    """Stationary-bootstrap one-sided test for H0: mean <= 0."""
    n = int(samples.size)
    if n < 10:
        return {
            "n_samples": n,
            "observed_mean": float("nan"),
            "pvalue_h0_mu_leq_0": float("nan"),
            "ci_95": [float("nan"), float("nan")],
            "pass_95": False,
            "reason": "insufficient_samples",
        }

    observed = float(np.mean(samples))
    rng = np.random.default_rng(seed)

    means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n=n, block_size=block_size, rng=rng)
        means[i] = float(np.mean(samples[idx]))

    means_series = pd.Series(means).replace([np.inf, -np.inf], np.nan).dropna()
    if means_series.empty:
        return {
            "n_samples": n,
            "observed_mean": observed,
            "pvalue_h0_mu_leq_0": float("nan"),
            "ci_95": [float("nan"), float("nan")],
            "pass_95": False,
            "reason": "invalid_bootstrap_distribution",
        }

    pvalue = float((means_series <= 0.0).mean())
    ci = [float(means_series.quantile(0.025)), float(means_series.quantile(0.975))]

    return {
        "n_samples": n,
        "observed_mean": observed,
        "pvalue_h0_mu_leq_0": pvalue,
        "ci_95": ci,
        "pass_95": bool(math.isfinite(pvalue) and pvalue < 0.05),
    }


def run_mean_reversion_pilot(config_path: Path) -> dict[str, Any]:
    """Run quiet-ranging mean-reversion pilot and export JSON result."""
    payload = load_execution_config(config_path)
    cfg = _build_backtest_config_from_pipeline(payload)
    data_paths = _default_data_paths(payload)
    outputs = payload.get("outputs", {})
    pilot_cfg = payload.get("mean_reversion_pilot", {})

    out_path = _resolve_path(
        outputs.get("mean_reversion_pilot_results_json", "results/mean_reversion_pilot_results.json")
    )
    if out_path is None:
        raise ValueError("Output path resolution failed for mean reversion pilot")

    loaded = load_execution_dataset(
        layer2_dataset_csv=data_paths["layer2_dataset_csv"],
        ofi_csv=data_paths["ofi_csv"],
        baseline_csv=data_paths["baseline_csv"],
        regime_csv=data_paths["regime_csv"],
        regime_column=data_paths["regime_column"],
        execution_cfg=cfg,
        require_baseline=False,
    )

    bars = loaded.frame.copy().sort_values("timestamp").reset_index(drop=True)
    bars = bars.loc[bars["regime"].astype(str) == "quiet_ranging"].copy()

    if bars.empty:
        raise ValueError("No bars found for regime_label=quiet_ranging")

    window = int(pilot_cfg.get("window_bars", 192))
    q_high = float(pilot_cfg.get("q_high", 0.90))
    q_low = float(pilot_cfg.get("q_low", 0.10))

    bars["q_high"] = _rolling_quantile(bars["ofi"], window=window, q=q_high)
    bars["q_low"] = _rolling_quantile(bars["ofi"], window=window, q=q_low)
    bars["forward_return_1"] = bars["close"].shift(-1) / bars["close"] - 1.0

    side = np.where(
        bars["ofi"].to_numpy(dtype=np.float64) > bars["q_high"].to_numpy(dtype=np.float64),
        -1.0,
        np.where(
            bars["ofi"].to_numpy(dtype=np.float64) < bars["q_low"].to_numpy(dtype=np.float64),
            1.0,
            0.0,
        ),
    )
    bars["pilot_side"] = side
    bars["pilot_trade_return"] = bars["pilot_side"] * bars["forward_return_1"]

    trade_returns = (
        pd.to_numeric(bars.loc[bars["pilot_side"] != 0.0, "pilot_trade_return"], errors="coerce")
        .dropna()
        .to_numpy(dtype=np.float64)
    )

    n_bootstrap = int(pilot_cfg.get("bootstrap_iterations", 2000))
    block_size = int(pilot_cfg.get("bootstrap_block_size", 16))
    random_seed = int(pilot_cfg.get("random_seed", 42))

    test = _bootstrap_mean_test(
        samples=trade_returns,
        n_bootstrap=n_bootstrap,
        block_size=block_size,
        seed=random_seed,
    )

    result = {
        "date_run_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": "POTENTIAL_FOLLOW_UP" if test.get("pass_95") else "NO_EVIDENCE",
        "hypothesis": "H0: mean(trade_return) <= 0",
        "configuration": {
            "regime_filter": "quiet_ranging",
            "signal_long_if_ofi_lt_q": q_low,
            "signal_short_if_ofi_gt_q": q_high,
            "rolling_window_bars": window,
            "bootstrap_iterations": n_bootstrap,
            "bootstrap_block_size": block_size,
        },
        "n_trades": int(trade_returns.size),
        "average_return_per_trade": float(np.mean(trade_returns)) if trade_returns.size > 0 else float("nan"),
        "bootstrap_test": test,
        "regime_source": loaded.regime_source,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    LOGGER.info("Mean-reversion pilot completed with n_trades=%s", result["n_trades"])
    return result


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quiet-ranging mean-reversion pilot")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXECUTION_CONFIG))
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    out = run_mean_reversion_pilot(config_path=Path(args.config))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
