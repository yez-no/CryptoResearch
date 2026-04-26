from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Layer3Config:
    vpin_window_bars: int = 96
    rank_window_bars: int = 672
    vpin_extreme_quantile: float = 0.80
    min_joined_rows: int = 1000
    max_null_ratio: float = 0.05
    min_vpin_extreme_coverage: float = 0.01
    max_vpin_extreme_coverage: float = 0.95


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


def build_layer3_dataset(
    layer2_dataset_df: pd.DataFrame,
    config: Layer3Config | None = None,
) -> pd.DataFrame:
    cfg = config or Layer3Config()

    required = ["timestamp", "close", "volume"]
    missing = [c for c in required if c not in layer2_dataset_df.columns]
    if missing:
        raise ValueError(f"layer2_dataset_df missing required columns: {missing}")

    merged = layer2_dataset_df.copy()
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True, errors="coerce")
    merged = merged.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    merged["close"] = pd.to_numeric(merged["close"], errors="coerce")
    merged["volume"] = pd.to_numeric(merged["volume"], errors="coerce")
    merged = merged.dropna(subset=["close", "volume"]).copy()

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

    if "l2_size_multiplier" in merged.columns:
        merged["l2_size_multiplier"] = pd.to_numeric(merged["l2_size_multiplier"], errors="coerce")
        merged["l2_size_multiplier"] = merged["l2_size_multiplier"].fillna(0.5)
    elif "regime_basis_extreme" in merged.columns:
        merged["l2_size_multiplier"] = np.where(
            _to_bool_flag(merged["regime_basis_extreme"]),
            1.0,
            0.5,
        )
    else:
        merged["l2_size_multiplier"] = 1.0

    if "forward_return_1" not in merged.columns:
        merged["forward_return_1"] = merged["close"].shift(-1) / merged["close"] - 1.0
    if "forward_abs_return_1" not in merged.columns:
        merged["forward_abs_return_1"] = merged["forward_return_1"].abs()

    merged["close_return_1"] = merged["close"].pct_change()
    flow_direction = np.sign(merged["close_return_1"]).fillna(0.0)
    merged["signed_volume"] = flow_direction * merged["volume"]

    rolling_total_volume = (
        merged["volume"].abs().rolling(window=cfg.vpin_window_bars, min_periods=cfg.vpin_window_bars).sum()
    )
    rolling_net_signed_volume = (
        merged["signed_volume"].rolling(window=cfg.vpin_window_bars, min_periods=cfg.vpin_window_bars).sum()
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        merged["l3_vpin_proxy"] = rolling_net_signed_volume.abs() / rolling_total_volume.replace(0.0, np.nan)

    vpin_proxy = pd.to_numeric(merged["l3_vpin_proxy"], errors="coerce")
    finite_mask = np.isfinite(vpin_proxy.to_numpy(dtype=np.float64))
    merged.loc[~finite_mask, "l3_vpin_proxy"] = np.nan

    merged["l3_vpin_pct_rank"] = rolling_percentile_rank(
        merged["l3_vpin_proxy"], cfg.rank_window_bars
    )

    merged["regime_vpin_extreme"] = merged["l3_vpin_pct_rank"] >= cfg.vpin_extreme_quantile
    merged["l3_size_multiplier"] = np.where(merged["regime_vpin_extreme"], 0.5, 1.0)
    merged["l3_toxic_extreme"] = merged["regime_vpin_extreme"].astype(bool)

    merged["regime_basis_extreme"] = _ensure_bool_col(merged, "regime_basis_extreme")
    merged["regime_funding_and_oi"] = _ensure_bool_col(merged, "regime_funding_and_oi")

    return merged


def evaluate_quality_gates(dataset_df: pd.DataFrame, config: Layer3Config | None = None) -> dict[str, Any]:
    cfg = config or Layer3Config()

    n_rows = int(len(dataset_df))
    null_ratio_vpin = float(dataset_df["l3_vpin_proxy"].isna().mean()) if n_rows > 0 else 1.0
    null_ratio_rank = float(dataset_df["l3_vpin_pct_rank"].isna().mean()) if n_rows > 0 else 1.0

    coverage = float(dataset_df["regime_vpin_extreme"].mean()) if n_rows > 0 else float("nan")

    failures: list[str] = []

    if n_rows < cfg.min_joined_rows:
        failures.append(f"joined_rows={n_rows} < min_joined_rows={cfg.min_joined_rows}")
    if null_ratio_vpin > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_vpin={null_ratio_vpin:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if null_ratio_rank > cfg.max_null_ratio:
        failures.append(
            f"null_ratio_vpin_rank={null_ratio_rank:.4f} > max_null_ratio={cfg.max_null_ratio:.4f}"
        )
    if not np.isfinite(coverage):
        failures.append("regime_vpin_extreme_coverage is not finite")
    else:
        if coverage < cfg.min_vpin_extreme_coverage:
            failures.append(
                "regime_vpin_extreme_coverage below minimum "
                f"({coverage:.4f} < {cfg.min_vpin_extreme_coverage:.4f})"
            )
        if coverage > cfg.max_vpin_extreme_coverage:
            failures.append(
                "regime_vpin_extreme_coverage above maximum "
                f"({coverage:.4f} > {cfg.max_vpin_extreme_coverage:.4f})"
            )

    return {
        "pass": len(failures) == 0,
        "failures": failures,
        "checks": {
            "joined_rows": n_rows,
            "null_ratio_vpin": null_ratio_vpin,
            "null_ratio_vpin_rank": null_ratio_rank,
            "regime_vpin_extreme_coverage": coverage,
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

    vpin_mask = _ensure_bool_col(analysis, "regime_vpin_extreme")
    basis_mask = _ensure_bool_col(analysis, "regime_basis_extreme")
    funding_oi_mask = _ensure_bool_col(analysis, "regime_funding_and_oi")

    baseline_abs = float(analysis["forward_abs_return_1"].mean())

    rows = [
        _ablation_row(
            analysis,
            name="vpin_only",
            mask=vpin_mask,
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="vpin_and_basis",
            mask=vpin_mask & basis_mask,
            baseline_abs=baseline_abs,
        ),
        _ablation_row(
            analysis,
            name="vpin_and_funding_oi",
            mask=vpin_mask & funding_oi_mask,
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
