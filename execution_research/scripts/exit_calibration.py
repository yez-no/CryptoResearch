"""Optional exit calibration via EVT (GPD) on training-set MAE."""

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
from scipy.stats import genpareto


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backtest import (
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


LOGGER = logging.getLogger(__name__)
DEFAULT_EXECUTION_CONFIG = PROJECT_ROOT / "execution_research" / "config" / "execution_params.json"


def _load_best_params(best_params_path: Path) -> BacktestParams:
    """Load selected parameter set from best_params.json."""
    with best_params_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    params = payload.get("selected_parameters", payload)
    return BacktestParams(
        p_long=float(params["p_long"]),
        p_short=float(params["p_short"]),
        window_bars=int(params["window_bars"]),
        atr_k=float(params["atr_k"]),
    )


def _compute_mae_atr_multiple(bars: pd.DataFrame) -> np.ndarray:
    """Compute per-trade MAE in ATR multiples from bar-level backtest output."""
    if "trade_id" not in bars.columns:
        raise ValueError("Bars missing trade_id column")

    trade_bars = bars.loc[bars["trade_id"].notna()].copy()
    if trade_bars.empty:
        return np.array([], dtype=np.float64)

    trade_bars["trade_id"] = trade_bars["trade_id"].astype("int64")

    mae_values: list[float] = []
    for _, grp in trade_bars.groupby("trade_id", sort=True):
        if grp.empty:
            continue

        entry_price = float(grp["entry_price"].iloc[0])
        entry_atr = float(grp["entry_atr"].iloc[0])
        side = float(np.sign(grp["position"].iloc[0]))

        if not math.isfinite(entry_price) or entry_price <= 0:
            continue
        if not math.isfinite(entry_atr) or entry_atr <= 0:
            continue
        if side == 0:
            continue

        if side > 0:
            adverse = np.maximum(entry_price - grp["low"].to_numpy(dtype=np.float64), 0.0)
        else:
            adverse = np.maximum(grp["high"].to_numpy(dtype=np.float64) - entry_price, 0.0)

        mae_abs = float(np.nanmax(adverse)) if adverse.size > 0 else 0.0
        mae_values.append(mae_abs / entry_atr)

    return np.asarray(mae_values, dtype=np.float64)


def calibrate_exit_with_evt(config_path: Path) -> dict[str, Any]:
    """Run EVT calibration on training split and write plain-text report."""
    payload = load_execution_config(config_path)
    cfg = _build_backtest_config_from_pipeline(payload)
    data_paths = _default_data_paths(payload)
    outputs = payload.get("outputs", {})
    splits = payload.get("splits", {})

    best_params_path = _resolve_path(outputs.get("best_params_json", "results/best_params.json"))
    report_path = _resolve_path(outputs.get("exit_calibration_report_txt", "results/exit_calibration_report.txt"))

    if best_params_path is None or not best_params_path.exists():
        raise FileNotFoundError(f"Best params JSON not found: {best_params_path}")
    if report_path is None:
        raise ValueError("Exit calibration report path resolution failed")

    params = _load_best_params(best_params_path)

    loaded = load_execution_dataset(
        layer2_dataset_csv=data_paths["layer2_dataset_csv"],
        ofi_csv=data_paths["ofi_csv"],
        baseline_csv=data_paths["baseline_csv"],
        regime_csv=data_paths["regime_csv"],
        regime_column=data_paths["regime_column"],
        execution_cfg=cfg,
        require_baseline=True,
    )

    train_frame = slice_timeframe(
        loaded.frame,
        start=splits["train_start"],
        end=splits["train_end"],
    )
    if train_frame.empty:
        raise ValueError("Training split is empty; cannot calibrate exit")

    bt = run_backtest(
        frame=train_frame,
        params=params,
        config=cfg,
        equity_start=100000.0,
        regime_source=loaded.regime_source,
    )

    mae = _compute_mae_atr_multiple(bt.bars)
    if mae.size < 30:
        raise ValueError(
            "Insufficient trade sample for EVT calibration. "
            f"need>=30, got={mae.size}"
        )

    u_quantile = 0.95
    target_quantile = 0.99

    threshold_u = float(np.quantile(mae, u_quantile))
    excess = mae[mae > threshold_u] - threshold_u
    if excess.size < 10:
        raise ValueError(
            "Insufficient exceedances above 95th percentile for stable GPD fit. "
            f"need>=10, got={excess.size}"
        )

    shape, _, scale = genpareto.fit(excess, floc=0.0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("GPD fit produced invalid scale parameter")

    tail_prob = (target_quantile - u_quantile) / (1.0 - u_quantile)
    tail_prob = min(max(float(tail_prob), 1e-9), 1.0 - 1e-9)
    stop_multiple = float(threshold_u + genpareto.ppf(tail_prob, c=shape, loc=0.0, scale=scale))

    report_lines = [
        "Execution Exit Calibration Report (EVT)",
        f"date_run_utc: {pd.Timestamp.now(tz='UTC').isoformat()}",
        f"training_range: {splits['train_start']} -> {splits['train_end']}",
        f"selected_params: p_long={params.p_long}, p_short={params.p_short}, W={params.window_bars}, k={params.atr_k}",
        f"n_trades_used: {int(mae.size)}",
        f"mae_mean_atr_multiple: {float(np.mean(mae)):.6f}",
        f"mae_median_atr_multiple: {float(np.median(mae)):.6f}",
        f"threshold_u_q95: {threshold_u:.6f}",
        f"n_exceedances: {int(excess.size)}",
        f"gpd_shape_xi: {float(shape):.6f}",
        f"gpd_scale_beta: {float(scale):.6f}",
        f"recommended_stop_k_q99: {stop_multiple:.6f}",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "recommended_stop_k_q99": stop_multiple,
        "threshold_u_q95": threshold_u,
        "n_trades": int(mae.size),
        "n_exceedances": int(excess.size),
        "report_path": str(report_path),
    }


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optional EVT exit calibration")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXECUTION_CONFIG))
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    out = calibrate_exit_with_evt(config_path=Path(args.config))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
