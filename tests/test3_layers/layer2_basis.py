from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Layer2Config:
    rolling_window_bars: int = 672
    basis_extreme_quantile: float = 0.80
    min_joined_rows: int = 1000
    max_null_ratio: float = 0.05
    max_median_spot_age_min: float = 120.0
    max_median_futures_age_min: float = 120.0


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


def _to_bool_flag(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        return pd.Series(False, index=series.index, dtype=bool)
    return (numeric != 0).astype(bool)


def _ensure_bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    return _to_bool_flag(df[col])


def build_layer2_dataset(
    futures_klines_df: pd.DataFrame,
    spot_klines_df: pd.DataFrame,
    layer1_dataset_df: pd.DataFrame,
    config: Layer2Config | None = None,
) -> pd.DataFrame:
    cfg = config or Layer2Config()

    if "timestamp" not in layer1_dataset_df.columns:
        raise ValueError("layer1_dataset_df must include timestamp")

    for req in ["timestamp", "close"]:
        if req not in futures_klines_df.columns:
            raise ValueError(f"futures_klines_df missing column: {req}")
        if req not in spot_klines_df.columns:
            raise ValueError(f"spot_klines_df missing column: {req}")

    base = layer1_dataset_df.copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True, errors="coerce")
    base = base.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    futures = futures_klines_df.copy()
    futures["timestamp"] = pd.to_datetime(futures["timestamp"], utc=True, errors="coerce")
    futures = futures.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    futures["close"] = pd.to_numeric(futures["close"], errors="coerce")
    futures = futures.dropna(subset=["close"]).copy()
    futures = futures.rename(columns={"timestamp": "futures_timestamp", "close": "futures_close"})

    spot = spot_klines_df.copy()
    spot["timestamp"] = pd.to_datetime(spot["timestamp"], utc=True, errors="coerce")
    spot = spot.dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)
    spot["close"] = pd.to_numeric(spot["close"], errors="coerce")
    spot = spot.dropna(subset=["close"]).copy()
    spot = spot.rename(columns={"timestamp": "spot_timestamp", "close": "spot_close"})

    merged = pd.merge_asof(
        left=base,
        right=futures[["futures_timestamp", "futures_close"]],
        left_on="timestamp",
        right_on="futures_timestamp",
        direction="backward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta(minutes=cfg.max_median_futures_age_min),
    )

    merged = pd.merge_asof(
        left=merged.sort_values("timestamp"),
        right=spot[["spot_timestamp", "spot_close"]],
        left_on="timestamp",
        right_on="spot_timestamp",
        direction="backward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta(minutes=cfg.max_median_spot_age_min),
    )

    merged["futures_age_min"] = (
        (merged["timestamp"] - merged["futures_timestamp"]).dt.total_seconds() / 60.0
    )
    merged["spot_age_min"] = (
        (merged["timestamp"] - merged["spot_timestamp"]).dt.total_seconds() / 60.0
    )

    merged["basis_abs"] = merged["futures_close"] - merged["spot_close"]
    with np.errstate(divide="ignore", invalid="ignore"):
        merged["basis_pct"] = merged["basis_abs"] / merged["spot_close"]

    basis_pct = pd.to_numeric(merged["basis_pct"], errors="coerce")
    finite_mask = np.isfinite(basis_pct.to_numpy(dtype=np.float64))
    merged.loc[~finite_mask, "basis_pct"] = np.nan

    merged["basis_abs_pct"] = merged["basis_pct"].abs()
    merged["l2_basis_pct_rank"] = rolling_percentile_rank(
        merged["basis_abs_pct"], cfg.rolling_window_bars
    )

    merged["regime_basis_extreme"] = merged["l2_basis_pct_rank"] >= cfg.basis_extreme_quantile
    merged["l2_size_multiplier"] = np.where(merged["regime_basis_extreme"], 1.0, 0.5)
    merged["l2_crowding_extreme"] = merged["regime_basis_extreme"].astype(bool)

    if "l1_size_multiplier" in merged.columns:
        merged["l1_size_multiplier"] = pd.to_numeric(merged["l1_size_multiplier"], errors="coerce")
        merged["l1_size_multiplier"] = merged["l1_size_multiplier"].fillna(0.5)
    elif "regime_funding_and_oi" in merged.columns:
        merged["l1_size_multiplier"] = np.where(
            _to_bool_flag(merged["regime_funding_and_oi"]),
            1.0,
            0.5,
        )
    else:
        merged["l1_size_multiplier"] = 1.0

    if "crowding_extreme" not in merged.columns:
        if "regime_funding_and_oi" in merged.columns:
            merged["crowding_extreme"] = _to_bool_flag(merged["regime_funding_and_oi"])
        else:
            merged["crowding_extreme"] = False

    merged["regime_oi_only"] = _ensure_bool_col(merged, "regime_oi_only")
    merged["regime_funding_only"] = _ensure_bool_col(merged, "regime_funding_only")

    return merged


def evaluate_quality_gates(dataset_df: pd.DataFrame, config: Layer2Config | None = None) -> dict[str, Any]:
    cfg = config or Layer2Config()

    n_rows = int(len(dataset_df))
    null_ratio_futures = float(dataset_df["futures_close"].isna().mean()) if n_rows > 0 else 1.0
    null_ratio_spot = float(dataset_df["spot_close"].isna().mean()) if n_rows > 0 else 1.0
    null_ratio_basis = float(dataset_df["basis_pct"].isna().mean()) if n_rows > 0 else 1.0

    median_spot_age = float(dataset_df["spot_age_min"].median(skipna=True)) if n_rows > 0 else float("nan")
    median_futures_age = float(dataset_df["futures_age_min"].median(skipna=True)) if n_rows > 0 else float("nan")

    basis_coverage = (
        float(dataset_df["regime_basis_extreme"].mean()) if n_rows > 0 else float("nan")
    )

    failures: list[str] = []

    if n_rows < cfg.min_joined_rows:
        failures.append(f"joined_rows={n_rows} < min_joined_rows={cfg.min_joined_rows}")
    if null_ratio_futures > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_futures={null_ratio_futures:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if null_ratio_spot > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_spot={null_ratio_spot:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if null_ratio_basis > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_basis={null_ratio_basis:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if not np.isfinite(median_spot_age) or median_spot_age > cfg.max_median_spot_age_min:
        failures.append(
            "median_spot_age_min is invalid or above threshold "
            f"({median_spot_age} > {cfg.max_median_spot_age_min})"
        )
    if not np.isfinite(median_futures_age) or median_futures_age > cfg.max_median_futures_age_min:
        failures.append(
            "median_futures_age_min is invalid or above threshold "
            f"({median_futures_age} > {cfg.max_median_futures_age_min})"
        )

    return {
        "pass": len(failures) == 0,
        "failures": failures,
        "checks": {
            "joined_rows": n_rows,
            "null_ratio_futures": null_ratio_futures,
            "null_ratio_spot": null_ratio_spot,
            "null_ratio_basis": null_ratio_basis,
            "median_spot_age_min": median_spot_age,
            "median_futures_age_min": median_futures_age,
            "regime_basis_extreme_coverage": basis_coverage,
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

    basis_mask = _ensure_bool_col(analysis, "regime_basis_extreme")
    oi_mask = _ensure_bool_col(analysis, "regime_oi_only")
    funding_mask = _ensure_bool_col(analysis, "regime_funding_only")

    baseline_abs = float(analysis["forward_abs_return_1"].mean())

    rows = [
        _ablation_row(
            analysis,
            name="basis_only",
            mask=basis_mask,
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="basis_and_oi",
            mask=basis_mask & oi_mask,
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="basis_and_funding",
            mask=basis_mask & funding_mask,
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
