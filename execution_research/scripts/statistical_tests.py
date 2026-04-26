"""Statistical tests and final gates for execution research evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kurtosis, norm, skew


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backtest import (
    PROJECT_ROOT,
    BacktestConfig,
    BacktestParams,
    _build_backtest_config_from_pipeline,
    _default_data_paths,
    _resolve_path,
    load_execution_config,
    load_execution_dataset,
    run_backtest,
    slice_timeframe,
)


DEFAULT_EXECUTION_CONFIG = PROJECT_ROOT / "execution_research" / "config" / "execution_params.json"
LOGGER = logging.getLogger(__name__)


def annualized_sharpe(returns: pd.Series | np.ndarray, periods_per_year: int) -> float:
    series = pd.to_numeric(pd.Series(returns), errors="coerce").dropna().astype(np.float64)
    if series.empty:
        return float("nan")
    vol = float(series.std(ddof=1))
    if not math.isfinite(vol) or vol <= 0:
        return float("nan")
    return float(series.mean() / vol * math.sqrt(periods_per_year))


def stationary_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be > 0")
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    p_restart = 1.0 / float(block_size)
    out = np.empty(n, dtype=np.int64)
    out[0] = int(rng.integers(0, n))

    for i in range(1, n):
        if float(rng.random()) < p_restart:
            out[i] = int(rng.integers(0, n))
        else:
            out[i] = (out[i - 1] + 1) % n

    return out


def bootstrap_sharpe_test(
    returns: pd.Series | np.ndarray,
    periods_per_year: int,
    n_bootstrap: int = 2000,
    block_size: int = 16,
    null_sharpe_annual: float = 0.0,
    random_seed: int = 42,
) -> dict[str, Any]:
    ret = pd.to_numeric(pd.Series(returns), errors="coerce").dropna().astype(np.float64)
    n = int(len(ret))
    if n < 10:
        return {
            "n_samples": n,
            "observed_sharpe_annual": float("nan"),
            "pvalue_h0_sharpe_leq_null": float("nan"),
            "ci_95": [float("nan"), float("nan")],
            "bootstrap_iterations": int(n_bootstrap),
            "block_size": int(block_size),
            "null_sharpe_annual": float(null_sharpe_annual),
            "pass_95": False,
            "reason": "insufficient_samples",
        }

    obs = annualized_sharpe(ret, periods_per_year=periods_per_year)
    rng = np.random.default_rng(seed=random_seed)

    sample = ret.to_numpy(dtype=np.float64)
    boot_sr = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n=n, block_size=block_size, rng=rng)
        boot_sr[i] = annualized_sharpe(sample[idx], periods_per_year=periods_per_year)

    boot_sr_series = pd.Series(boot_sr).replace([np.inf, -np.inf], np.nan).dropna()

    if boot_sr_series.empty:
        pval = float("nan")
        ci = [float("nan"), float("nan")]
    else:
        pval = float((boot_sr_series <= null_sharpe_annual).mean())
        ci = [
            float(boot_sr_series.quantile(0.025)),
            float(boot_sr_series.quantile(0.975)),
        ]

    return {
        "n_samples": n,
        "observed_sharpe_annual": float(obs),
        "pvalue_h0_sharpe_leq_null": pval,
        "ci_95": ci,
        "bootstrap_iterations": int(n_bootstrap),
        "block_size": int(block_size),
        "null_sharpe_annual": float(null_sharpe_annual),
        "pass_95": bool(math.isfinite(pval) and pval < 0.05),
    }


def _psr_core(
    returns: pd.Series | np.ndarray,
    sr_benchmark_annual: float,
    periods_per_year: int,
) -> dict[str, Any]:
    ret = pd.to_numeric(pd.Series(returns), errors="coerce").dropna().astype(np.float64)
    n = int(len(ret))
    if n < 10:
        return {
            "psr": float("nan"),
            "z_score": float("nan"),
            "n_samples": n,
            "sr_hat_annual": float("nan"),
            "sr_benchmark_annual": float(sr_benchmark_annual),
            "skew": float("nan"),
            "kurtosis": float("nan"),
        }

    sr_hat_annual = annualized_sharpe(ret, periods_per_year=periods_per_year)
    if not math.isfinite(sr_hat_annual):
        return {
            "psr": float("nan"),
            "z_score": float("nan"),
            "n_samples": n,
            "sr_hat_annual": float(sr_hat_annual),
            "sr_benchmark_annual": float(sr_benchmark_annual),
            "skew": float("nan"),
            "kurtosis": float("nan"),
        }

    sr_hat = sr_hat_annual / math.sqrt(periods_per_year)
    sr_b = float(sr_benchmark_annual) / math.sqrt(periods_per_year)

    ret_np = ret.to_numpy(dtype=np.float64)
    sk = float(skew(ret_np, bias=False)) if n >= 3 else 0.0
    ku = float(kurtosis(ret_np, fisher=False, bias=False)) if n >= 4 else 3.0
    if not math.isfinite(sk):
        sk = 0.0
    if not math.isfinite(ku):
        ku = 3.0

    denom = 1.0 - sk * sr_hat + ((ku - 1.0) / 4.0) * (sr_hat ** 2)
    if denom <= 0 or not math.isfinite(denom):
        return {
            "psr": float("nan"),
            "z_score": float("nan"),
            "n_samples": n,
            "sr_hat_annual": float(sr_hat_annual),
            "sr_benchmark_annual": float(sr_benchmark_annual),
            "skew": sk,
            "kurtosis": ku,
        }

    z_score = (sr_hat - sr_b) * math.sqrt(n - 1.0) / math.sqrt(denom)
    psr = float(norm.cdf(z_score))

    return {
        "psr": psr,
        "z_score": float(z_score),
        "n_samples": n,
        "sr_hat_annual": float(sr_hat_annual),
        "sr_benchmark_annual": float(sr_benchmark_annual),
        "skew": sk,
        "kurtosis": ku,
    }


def probabilistic_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    benchmark_sharpe_annual: float,
    periods_per_year: int,
) -> dict[str, Any]:
    return _psr_core(
        returns=returns,
        sr_benchmark_annual=benchmark_sharpe_annual,
        periods_per_year=periods_per_year,
    )


def expected_max_sharpe(
    candidate_sharpes_annual: pd.Series | np.ndarray,
) -> float:
    series = pd.to_numeric(pd.Series(candidate_sharpes_annual), errors="coerce").dropna().astype(np.float64)
    n_trials = int(len(series))
    if n_trials <= 1:
        return 0.0

    mu = float(series.mean())
    sigma = float(series.std(ddof=1))
    if not math.isfinite(sigma) or sigma <= 0:
        return mu

    gamma = 0.5772156649015329
    z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return float(mu + sigma * ((1.0 - gamma) * z1 + gamma * z2))


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    candidate_sharpes_annual: pd.Series | np.ndarray,
    periods_per_year: int,
) -> dict[str, Any]:
    sr_star_annual = expected_max_sharpe(candidate_sharpes_annual)
    core = _psr_core(
        returns=returns,
        sr_benchmark_annual=sr_star_annual,
        periods_per_year=periods_per_year,
    )

    dsr = core["psr"]
    pvalue = float(1.0 - dsr) if math.isfinite(dsr) else float("nan")

    return {
        "dsr": float(dsr) if math.isfinite(dsr) else float("nan"),
        "pvalue": pvalue,
        "expected_max_sharpe_annual": float(sr_star_annual),
        "n_trials": int(pd.to_numeric(pd.Series(candidate_sharpes_annual), errors="coerce").dropna().shape[0]),
        "z_score": core["z_score"],
        "sr_hat_annual": core["sr_hat_annual"],
        "skew": core["skew"],
        "kurtosis": core["kurtosis"],
    }


def _default_newey_west_lags(n: int) -> int:
    if n <= 1:
        return 1
    return max(1, int(4 * ((n / 100.0) ** (2 / 9))))


def newey_west_signal_regression(
    frame: pd.DataFrame,
    signal_col: str,
    regime_col: str,
    forward_return_col: str = "forward_return_1",
    max_lags: int | None = None,
) -> dict[str, Any]:
    required = [signal_col, regime_col, forward_return_col]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Regression frame missing columns: {missing}")

    reg = frame[required].copy()
    reg[signal_col] = pd.to_numeric(reg[signal_col], errors="coerce")
    reg[regime_col] = pd.to_numeric(reg[regime_col], errors="coerce")
    reg[forward_return_col] = pd.to_numeric(reg[forward_return_col], errors="coerce")
    reg = reg.dropna().reset_index(drop=True)

    n = int(len(reg))
    if n < 30:
        return {
            "n_samples": n,
            "coefficients": {},
            "pvalues": {},
            "tvalues": {},
            "r_squared": float("nan"),
            "max_lags": int(max_lags or 1),
            "status": "insufficient_samples",
        }

    reg["interaction"] = reg[signal_col] * reg[regime_col]
    x = sm.add_constant(reg[[signal_col, regime_col, "interaction"]], has_constant="add")
    y = reg[forward_return_col]

    nlags = int(max_lags) if max_lags is not None else _default_newey_west_lags(n)
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": nlags})

    coeff = {str(k): float(v) for k, v in model.params.items()}
    pvals = {str(k): float(v) for k, v in model.pvalues.items()}
    tvals = {str(k): float(v) for k, v in model.tvalues.items()}

    return {
        "n_samples": n,
        "coefficients": coeff,
        "pvalues": pvals,
        "tvalues": tvals,
        "r_squared": float(model.rsquared),
        "max_lags": nlags,
        "status": "ok",
    }


def diebold_mariano_test(
    loss_a: pd.Series | np.ndarray,
    loss_b: pd.Series | np.ndarray,
    h: int = 1,
) -> dict[str, Any]:
    a = pd.to_numeric(pd.Series(loss_a), errors="coerce")
    b = pd.to_numeric(pd.Series(loss_b), errors="coerce")

    joined = pd.concat([a, b], axis=1).dropna()
    joined.columns = ["loss_a", "loss_b"]
    if joined.empty:
        return {
            "dm_stat": float("nan"),
            "pvalue": float("nan"),
            "n_samples": 0,
            "mean_loss_diff": float("nan"),
            "h": int(h),
            "status": "empty",
        }

    d = (joined["loss_a"] - joined["loss_b"]).astype(np.float64)
    n = int(len(d))
    if n < 5:
        return {
            "dm_stat": float("nan"),
            "pvalue": float("nan"),
            "n_samples": n,
            "mean_loss_diff": float(d.mean()),
            "h": int(h),
            "status": "insufficient_samples",
        }

    mean_d = float(d.mean())
    h_used = max(1, int(h))

    d_np = d.to_numpy(dtype=np.float64)
    gamma0 = float(np.var(d_np, ddof=1))
    long_var = gamma0

    for lag in range(1, h_used):
        cov = float(np.cov(d_np[lag:], d_np[:-lag], ddof=1)[0, 1])
        long_var += 2.0 * (1.0 - lag / h_used) * cov

    if long_var <= 0 or not math.isfinite(long_var):
        return {
            "dm_stat": float("nan"),
            "pvalue": float("nan"),
            "n_samples": n,
            "mean_loss_diff": mean_d,
            "h": h_used,
            "status": "invalid_long_run_variance",
        }

    dm_stat = mean_d / math.sqrt(long_var / n)
    harvey_adj = math.sqrt((n + 1 - 2 * h_used + (h_used * (h_used - 1)) / n) / n)
    dm_stat *= harvey_adj
    pvalue = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))

    return {
        "dm_stat": float(dm_stat),
        "pvalue": pvalue,
        "n_samples": n,
        "mean_loss_diff": mean_d,
        "h": h_used,
        "status": "ok",
    }


def _to_rel_display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_execution_lock(
    lock_dir: Path,
    artifacts: dict[str, Path],
    gate_summary: dict[str, Any],
) -> dict[str, str]:
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_id = f"execution_lock_{datetime.now(timezone.utc).strftime('%Y_%m_%d')}"
    locked_at = datetime.now(timezone.utc).isoformat()

    rows: list[dict[str, Any]] = []
    for key, artifact_path in artifacts.items():
        if not artifact_path.exists():
            continue
        rows.append(
            {
                "lock_id": lock_id,
                "artifact_key": key,
                "artifact_path": _to_rel_display(artifact_path),
                "artifact_sha256": _sha256(artifact_path),
                "file_size_bytes": int(artifact_path.stat().st_size),
                "locked_at_utc": locked_at,
            }
        )

    lock_csv = lock_dir / "execution_lock.csv"
    pd.DataFrame(rows).to_csv(lock_csv, index=False)

    lock_meta = {
        "lock_id": lock_id,
        "status": "VALID",
        "locked_at_utc": locked_at,
        "artifacts_count": int(len(rows)),
        "gate_summary": gate_summary,
    }
    lock_meta_path = lock_dir / "execution_lock.meta.json"
    with lock_meta_path.open("w", encoding="utf-8") as f:
        json.dump(lock_meta, f, indent=2)

    return {
        "lock_id": lock_id,
        "lock_csv": _to_rel_display(lock_csv),
        "lock_meta_json": _to_rel_display(lock_meta_path),
    }


def _write_test_set_summary_md(out_path: Path, summary: dict[str, Any]) -> None:
    """Write concise PASS/FAIL markdown summary for governance review."""
    status = str(summary.get("status", "UNKNOWN")).upper()
    banner = "# PASS" if status == "PASS" else "# FAIL"

    metrics = summary.get("metrics", {})
    dsr = summary.get("deflated_sharpe_ratio", {})
    gates = summary.get("gate_checks", {})
    beta_info = gates.get("beta1_significant", {})

    lines = [
        "# Test Set Summary",
        "",
        banner,
        "",
        f"- Date (UTC): {summary.get('date_run_utc')}",
        f"- Regime source: {summary.get('regime_source')}",
        "",
        "## Selected Parameters",
        f"- p_long: {summary.get('selected_parameters', {}).get('p_long')}",
        f"- p_short: {summary.get('selected_parameters', {}).get('p_short')}",
        f"- window_bars: {summary.get('selected_parameters', {}).get('window_bars')}",
        f"- atr_k: {summary.get('selected_parameters', {}).get('atr_k')}",
        "",
        "## Core Metrics",
        f"- Sharpe (annualized): {metrics.get('sharpe')}",
        f"- Max drawdown (%): {metrics.get('max_drawdown_pct')}",
        f"- Trade drop (%): {metrics.get('trade_drop_pct')}",
        f"- DSR p-value: {dsr.get('pvalue')}",
        "",
        "## Gate Checks",
        f"- DSR p-value < alpha: {gates.get('dsr_pvalue_lt_alpha', {}).get('pass')}",
        f"- MDD < threshold: {gates.get('mdd_lt_threshold_pct', {}).get('pass')}",
        f"- Trade drop < threshold: {gates.get('trade_drop_lt_threshold_pct', {}).get('pass')}",
        f"- Beta1 significant: {gates.get('beta1_significant', {}).get('pass')} "
        f"(beta={beta_info.get('value')}, p={beta_info.get('pvalue')})",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_best_params(path: Path) -> BacktestParams:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    params = payload.get("selected_parameters", payload)
    return BacktestParams(
        p_long=float(params["p_long"]),
        p_short=float(params["p_short"]),
        window_bars=int(params["window_bars"]),
        atr_k=float(params["atr_k"]),
    )


def evaluate_test_set(
    config_path: Path,
    best_params_path: Path,
    grid_summary_path: Path,
    out_json_path: Path,
    out_bars_path: Path,
    out_summary_md_path: Path,
    write_lock: bool = True,
) -> dict[str, Any]:
    cfg_payload = load_execution_config(config_path)
    backtest_cfg: BacktestConfig = _build_backtest_config_from_pipeline(cfg_payload)
    data_paths = _default_data_paths(cfg_payload)
    stats_cfg = cfg_payload.get("statistical_tests", {})
    splits = cfg_payload.get("splits", {})

    loaded = load_execution_dataset(
        layer2_dataset_csv=data_paths["layer2_dataset_csv"],
        ofi_csv=data_paths["ofi_csv"],
        baseline_csv=data_paths["baseline_csv"],
        regime_csv=data_paths["regime_csv"],
        regime_column=data_paths["regime_column"],
        execution_cfg=backtest_cfg,
        require_baseline=True,
    )

    if str(loaded.regime_source).startswith("proxy"):
        raise ValueError(
            "Final test-set evaluation cannot run with proxy regime source. "
            "Provide execution_research/inputs/hmm/hmm_regime_history.csv."
        )

    test_frame = slice_timeframe(
        loaded.frame,
        start=splits.get("test_start"),
        end=splits.get("test_end"),
    )
    if test_frame.empty:
        raise ValueError("Test split is empty after applying time window")

    best_params = _parse_best_params(best_params_path)
    bt_result = run_backtest(
        frame=test_frame,
        params=best_params,
        config=backtest_cfg,
        equity_start=100000.0,
        regime_source=loaded.regime_source,
    )

    if grid_summary_path.exists():
        grid_df = pd.read_csv(grid_summary_path)
        if "split" in grid_df.columns and "sharpe" in grid_df.columns:
            train_sharpes = grid_df.loc[grid_df["split"].astype(str) == "train", "sharpe"]
        elif "sharpe" in grid_df.columns:
            train_sharpes = grid_df["sharpe"]
        else:
            train_sharpes = pd.Series(dtype=np.float64)
    else:
        train_sharpes = pd.Series(dtype=np.float64)

    dsr = deflated_sharpe_ratio(
        returns=bt_result.bars["strategy_return"],
        candidate_sharpes_annual=train_sharpes,
        periods_per_year=backtest_cfg.periods_per_year,
    )

    reg_frame = bt_result.bars.copy()
    reg_frame["regime_trending"] = reg_frame["regime"].astype(str).isin(set(backtest_cfg.entry_regimes)).astype(int)

    regression = newey_west_signal_regression(
        frame=reg_frame,
        signal_col="ofi",
        regime_col="regime_trending",
        forward_return_col="forward_return_1",
        max_lags=stats_cfg.get("newey_west_max_lags"),
    )

    beta1 = float(regression.get("coefficients", {}).get("ofi", float("nan")))
    beta1_p = float(regression.get("pvalues", {}).get("ofi", float("nan")))

    dsr_alpha = float(stats_cfg.get("dsr_alpha", 0.05))
    mdd_threshold = float(stats_cfg.get("max_mdd_threshold_pct", 40.0))
    trade_drop_threshold = float(stats_cfg.get("trade_drop_threshold_pct", 35.0))
    beta_alpha = float(stats_cfg.get("signal_beta_alpha", 0.05))

    mdd_pct = float(bt_result.metrics.get("max_drawdown_pct", float("nan")))
    trade_drop_pct = float(bt_result.metrics.get("trade_drop_pct", float("nan")))

    gate_dsr = bool(math.isfinite(dsr.get("pvalue", float("nan"))) and dsr["pvalue"] < dsr_alpha)
    gate_mdd = bool(math.isfinite(mdd_pct) and mdd_pct < mdd_threshold)
    gate_trade_drop = bool(math.isfinite(trade_drop_pct) and trade_drop_pct < trade_drop_threshold)
    gate_beta = bool(math.isfinite(beta1_p) and beta1_p < beta_alpha)

    overall_pass = gate_dsr and gate_mdd and gate_trade_drop and gate_beta

    out_summary = {
        "test": "Execution Research Test Set Evaluation",
        "date_run_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if overall_pass else "FAIL",
        "research_validity": True,
        "selected_parameters": {
            "p_long": best_params.p_long,
            "p_short": best_params.p_short,
            "window_bars": best_params.window_bars,
            "atr_k": best_params.atr_k,
        },
        "metrics": bt_result.metrics,
        "deflated_sharpe_ratio": dsr,
        "regression_newey_west": regression,
        "gate_checks": {
            "dsr_pvalue_lt_alpha": {
                "value": dsr.get("pvalue"),
                "threshold": dsr_alpha,
                "pass": gate_dsr,
            },
            "mdd_lt_threshold_pct": {
                "value": mdd_pct,
                "threshold": mdd_threshold,
                "pass": gate_mdd,
            },
            "trade_drop_lt_threshold_pct": {
                "value": trade_drop_pct,
                "threshold": trade_drop_threshold,
                "pass": gate_trade_drop,
            },
            "beta1_significant": {
                "value": beta1,
                "pvalue": beta1_p,
                "alpha": beta_alpha,
                "pass": gate_beta,
            },
        },
        "regime_source": loaded.regime_source,
        "note": "Final evaluation used strict HMM regime history with backward as-of join.",
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    out_bars_path.parent.mkdir(parents=True, exist_ok=True)
    bt_result.bars.to_csv(out_bars_path, index=False)

    _write_test_set_summary_md(out_summary_md_path, out_summary)

    if overall_pass and write_lock:
        lock_info = _write_execution_lock(
            lock_dir=PROJECT_ROOT / "execution_research" / "locks",
            artifacts={
                "execution_config_json": _resolve_path(config_path) or config_path,
                "best_params_json": _resolve_path(best_params_path) or best_params_path,
                "test_set_metrics_json": out_json_path,
                "test_set_bars_csv": out_bars_path,
            },
            gate_summary=out_summary["gate_checks"],
        )
        out_summary["lock_artifacts"] = lock_info

        with out_json_path.open("w", encoding="utf-8") as f:
            json.dump(out_summary, f, indent=2)

    return out_summary


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run execution research final statistical test gates")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXECUTION_CONFIG))
    parser.add_argument("--best-params", type=str, default=None)
    parser.add_argument("--grid-summary", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-bars", type=str, default=None)
    parser.add_argument("--out-summary-md", type=str, default=None)
    parser.add_argument("--no-lock", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()

    payload = load_execution_config(args.config)
    outputs = payload.get("outputs", {})

    best_params_path = _resolve_path(
        args.best_params or outputs.get("best_params_json", "results/best_params.json")
    )
    grid_summary_path = _resolve_path(
        args.grid_summary or outputs.get("grid_search_summary_csv", "results/grid_search_summary.csv")
    )
    out_json_path = _resolve_path(
        args.out_json or outputs.get("test_set_metrics_json", "results/test_set_metrics.json")
    )
    out_bars_path = _resolve_path(
        args.out_bars or outputs.get("selected_test_bars_csv", "results/selected_test_bars.csv")
    )
    out_summary_md_path = _resolve_path(
        args.out_summary_md or outputs.get("test_set_summary_md", "results/test_set_summary.md")
    )

    if best_params_path is None or not best_params_path.exists():
        raise FileNotFoundError(f"Best params JSON not found: {best_params_path}")
    if grid_summary_path is None:
        raise FileNotFoundError("Grid summary path resolution failed")
    if out_json_path is None or out_bars_path is None or out_summary_md_path is None:
        raise ValueError("Output path resolution failed")

    summary = evaluate_test_set(
        config_path=Path(args.config),
        best_params_path=best_params_path,
        grid_summary_path=grid_summary_path,
        out_json_path=out_json_path,
        out_bars_path=out_bars_path,
        out_summary_md_path=out_summary_md_path,
        write_lock=not args.no_lock,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
