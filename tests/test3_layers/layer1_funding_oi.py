from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Layer1Config:
    rolling_window_bars: int = 672
    funding_extreme_quantile: float = 0.80
    oi_extreme_quantile: float = 0.80
    min_joined_rows: int = 1000
    max_null_ratio: float = 0.05
    max_median_funding_age_min: float = 720.0
    max_median_oi_age_min: float = 120.0


def load_klines_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Klines file not found: {path}")

    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Klines CSV missing columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().all():
        raise ValueError("Unable to parse klines timestamp as UTC")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"]).copy()
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return df.reset_index(drop=True)


def _percentile_rank_last(values: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    last = values[-1]
    if not np.isfinite(last):
        return float("nan")
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.mean(finite <= last))


def rolling_percentile_rank(series: pd.Series, window: int) -> pd.Series:
    if window < 2:
        raise ValueError("rolling window must be >= 2")
    return series.rolling(window=window, min_periods=window).apply(_percentile_rank_last, raw=True)


def build_layer1_dataset(
    klines_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    open_interest_df: pd.DataFrame,
    config: Layer1Config | None = None,
) -> pd.DataFrame:
    cfg = config or Layer1Config()

    base = klines_df.copy().sort_values("timestamp").reset_index(drop=True)

    funding = funding_df.copy().sort_values("timestamp").reset_index(drop=True)
    funding = funding.rename(columns={"timestamp": "funding_timestamp"})

    oi = open_interest_df.copy().sort_values("timestamp").reset_index(drop=True)
    oi = oi.rename(columns={"timestamp": "oi_timestamp"})

    merged = pd.merge_asof(
        left=base,
        right=funding,
        left_on="timestamp",
        right_on="funding_timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    merged = pd.merge_asof(
        left=merged.sort_values("timestamp"),
        right=oi,
        left_on="timestamp",
        right_on="oi_timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    merged["funding_age_min"] = (
        (merged["timestamp"] - merged["funding_timestamp"]).dt.total_seconds() / 60.0
    )
    merged["oi_age_min"] = (
        (merged["timestamp"] - merged["oi_timestamp"]).dt.total_seconds() / 60.0
    )

    merged["funding_abs"] = merged["funding_rate"].abs()
    merged["oi_delta"] = merged["open_interest"].pct_change()

    merged["funding_abs_pct_rank"] = rolling_percentile_rank(
        merged["funding_abs"], cfg.rolling_window_bars
    )
    merged["oi_delta_pct_rank"] = rolling_percentile_rank(
        merged["oi_delta"], cfg.rolling_window_bars
    )

    merged["regime_funding_only"] = merged["funding_abs_pct_rank"] >= cfg.funding_extreme_quantile
    merged["regime_oi_only"] = merged["oi_delta_pct_rank"] >= cfg.oi_extreme_quantile
    merged["regime_funding_and_oi"] = (
        merged["regime_funding_only"] & merged["regime_oi_only"]
    )

    merged["forward_return_1"] = merged["close"].shift(-1) / merged["close"] - 1.0
    merged["forward_return_3"] = merged["close"].shift(-3) / merged["close"] - 1.0
    merged["forward_abs_return_1"] = merged["forward_return_1"].abs()
    merged["forward_abs_return_3"] = merged["forward_return_3"].abs()

    close_ret = merged["close"].pct_change()
    merged["forward_realized_vol_3"] = close_ret.rolling(window=3).std(ddof=1).shift(-3)

    return merged


def evaluate_quality_gates(dataset_df: pd.DataFrame, config: Layer1Config | None = None) -> dict[str, Any]:
    cfg = config or Layer1Config()

    n_rows = int(len(dataset_df))
    null_ratio_funding = float(dataset_df["funding_rate"].isna().mean()) if n_rows > 0 else 1.0
    null_ratio_oi = float(dataset_df["open_interest"].isna().mean()) if n_rows > 0 else 1.0

    median_funding_age = float(dataset_df["funding_age_min"].median(skipna=True)) if n_rows > 0 else float("nan")
    median_oi_age = float(dataset_df["oi_age_min"].median(skipna=True)) if n_rows > 0 else float("nan")

    coverage_and = (
        float(dataset_df["regime_funding_and_oi"].mean()) if n_rows > 0 else float("nan")
    )

    failures: list[str] = []

    if n_rows < cfg.min_joined_rows:
        failures.append(f"joined_rows={n_rows} < min_joined_rows={cfg.min_joined_rows}")
    if null_ratio_funding > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_funding={null_ratio_funding:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if null_ratio_oi > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_open_interest={null_ratio_oi:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if not np.isfinite(median_funding_age) or median_funding_age > cfg.max_median_funding_age_min:
        failures.append(
            "median_funding_age_min is invalid or above threshold "
            f"({median_funding_age} > {cfg.max_median_funding_age_min})"
        )
    if not np.isfinite(median_oi_age) or median_oi_age > cfg.max_median_oi_age_min:
        failures.append(
            "median_oi_age_min is invalid or above threshold "
            f"({median_oi_age} > {cfg.max_median_oi_age_min})"
        )

    return {
        "pass": len(failures) == 0,
        "failures": failures,
        "checks": {
            "joined_rows": n_rows,
            "null_ratio_funding": null_ratio_funding,
            "null_ratio_open_interest": null_ratio_oi,
            "median_funding_age_min": median_funding_age,
            "median_oi_age_min": median_oi_age,
            "regime_funding_and_oi_coverage": coverage_and,
        },
        "config": asdict(cfg),
    }


def _ablation_row(df: pd.DataFrame, name: str, mask: pd.Series, baseline_abs: float) -> dict[str, Any]:
    active = df.loc[mask.fillna(False)].copy()
    n_total = int(len(df))
    n_active = int(len(active))

    if n_active == 0:
        return {
            "variant": name,
            "n_active": n_active,
            "coverage": 0.0,
            "mean_forward_return_1": float("nan"),
            "mean_forward_abs_return_1": float("nan"),
            "positive_rate": float("nan"),
            "uplift_abs_vs_unconditional": float("nan"),
        }

    mean_ret = float(active["forward_return_1"].mean())
    mean_abs = float(active["forward_abs_return_1"].mean())
    pos_rate = float((active["forward_return_1"] > 0).mean())

    uplift = float("nan")
    if np.isfinite(baseline_abs) and baseline_abs > 0:
        uplift = float(mean_abs / baseline_abs)

    return {
        "variant": name,
        "n_active": n_active,
        "coverage": float(n_active / n_total) if n_total > 0 else float("nan"),
        "mean_forward_return_1": mean_ret,
        "mean_forward_abs_return_1": mean_abs,
        "positive_rate": pos_rate,
        "uplift_abs_vs_unconditional": uplift,
    }


def run_ablation_framework(dataset_df: pd.DataFrame) -> pd.DataFrame:
    analysis = dataset_df.dropna(subset=["forward_return_1", "forward_abs_return_1"]).copy()
    if analysis.empty:
        return pd.DataFrame(
            columns=[
                "variant",
                "n_active",
                "coverage",
                "mean_forward_return_1",
                "mean_forward_abs_return_1",
                "positive_rate",
                "uplift_abs_vs_unconditional",
            ]
        )

    baseline_abs = float(analysis["forward_abs_return_1"].mean())

    rows = [
        _ablation_row(
            analysis,
            name="funding_only",
            mask=analysis["regime_funding_only"],
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="oi_only",
            mask=analysis["regime_oi_only"],
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="funding_and_oi",
            mask=analysis["regime_funding_and_oi"],
            baseline_abs=baseline_abs,
        ),
    ]

    baseline_row = {
        "variant": "unconditional",
        "n_active": int(len(analysis)),
        "coverage": 1.0,
        "mean_forward_return_1": float(analysis["forward_return_1"].mean()),
        "mean_forward_abs_return_1": baseline_abs,
        "positive_rate": float((analysis["forward_return_1"] > 0).mean()),
        "uplift_abs_vs_unconditional": 1.0,
    }

    out = pd.DataFrame([baseline_row] + rows)
    return out
