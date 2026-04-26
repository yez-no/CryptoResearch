from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from tqdm import tqdm

from tests.test2b_vp_respec.vp_specs import (
	_build_vp_snapshot_from_arrays,
	iter_rolling_windows,
	iter_weekly_anchor_windows,
	zone_and_binvol_percentile,
)


LOGGER = logging.getLogger(__name__)

MIN_SAMPLES_PER_GROUP = 500
ALPHA = 0.05
PASS_RATIO = 1.10
FAIL_RATIO = 1.00


def _safe_ratio(a: float, b: float) -> float:
	if b == 0:
		return float("inf")
	return float(a / b)


def _forward_metrics(
	close_values: np.ndarray,
	high_values: np.ndarray,
	low_values: np.ndarray,
	idx: int,
	forward_bars: int,
) -> tuple[float, float]:
	end_idx = idx + 1 + forward_bars
	if end_idx > len(close_values):
		return float("nan"), float("nan")

	close_now = float(close_values[idx])
	if close_now <= 0:
		return float("nan"), float("nan")

	forward_closes = close_values[idx + 1 : end_idx]
	forward_high = float(np.max(high_values[idx + 1 : end_idx]))
	forward_low = float(np.min(low_values[idx + 1 : end_idx]))

	prices = np.concatenate(([close_now], forward_closes.astype(np.float64)))
	returns = np.diff(prices) / prices[:-1]
	if len(returns) > 1:
		forward_realized_vol = float(np.std(returns, ddof=1))
	elif len(returns) == 1:
		forward_realized_vol = float(abs(returns[0]))
	else:
		forward_realized_vol = float("nan")

	forward_range = float((forward_high - forward_low) / close_now)
	return forward_realized_vol, forward_range


def _spec_iterator(df: pd.DataFrame, spec_name: str):
	n = spec_name.strip().upper()
	if n in {"A", "SPECA", "SPEC_A"}:
		return iter_rolling_windows(df, hours=72), "A"
	if n in {"B", "SPECB", "SPEC_B"}:
		return iter_rolling_windows(df, hours=48), "B"
	if n in {"C", "SPECC", "SPEC_C"}:
		return iter_weekly_anchor_windows(df), "C"
	raise ValueError(f"Unknown spec_name: {spec_name}")


def build_dataset_for_spec(
	klines_df: pd.DataFrame,
	spec_name: str,
	forward_bars: int = 3,
	n_bins: int = 100,
) -> pd.DataFrame:
	required = {"timestamp", "open", "high", "low", "close", "volume"}
	missing = required.difference(klines_df.columns)
	if missing:
		raise ValueError(f"klines_df missing columns: {sorted(missing)}")

	df = klines_df.copy().sort_values("timestamp").reset_index(drop=True)
	df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

	close_values = df["close"].to_numpy(dtype=np.float64)
	high_values = df["high"].to_numpy(dtype=np.float64)
	low_values = df["low"].to_numpy(dtype=np.float64)
	volume_values = df["volume"].to_numpy(dtype=np.float64)
	timestamps = df["timestamp"].to_numpy()

	it, normalized_spec = _spec_iterator(df, spec_name)
	records: list[dict[str, Any]] = []

	for idx, start_idx, end_idx in tqdm(it, desc=f"Build dataset spec {normalized_spec}", unit="row"):
		if idx + forward_bars >= len(df):
			break

		vp_snapshot = _build_vp_snapshot_from_arrays(
			low_values=low_values[start_idx:end_idx],
			high_values=high_values[start_idx:end_idx],
			close_values=close_values[start_idx:end_idx],
			volume_values=volume_values[start_idx:end_idx],
			n_bins=n_bins,
		)

		price_now = float(close_values[idx])
		zone, bin_vol_at_price = zone_and_binvol_percentile(price_now, vp_snapshot)
		forward_realized_vol, forward_range = _forward_metrics(
			close_values=close_values,
			high_values=high_values,
			low_values=low_values,
			idx=idx,
			forward_bars=forward_bars,
		)

		records.append(
			{
				"timestamp": pd.Timestamp(timestamps[idx]),
				"spec_name": normalized_spec,
				"zone": zone,
				"forward_realized_vol": forward_realized_vol,
				"forward_range": forward_range,
				"close": price_now,
				"bin_vol_at_price": float(bin_vol_at_price),
				"q20_vol": float(vp_snapshot["q20_vol"]),
				"q80_vol": float(vp_snapshot["q80_vol"]),
			}
		)

	result = pd.DataFrame(records)
	result = result.dropna(subset=["forward_realized_vol", "forward_range"]).reset_index(drop=True)
	LOGGER.info("Built dataset for spec %s with %s rows", normalized_spec, f"{len(result):,}")
	return result


def _to_float_or_none(value: float) -> float | None:
	if value is None:
		return None
	if not np.isfinite(value):
		return None
	return float(value)


def evaluate_spec(dataset_df: pd.DataFrame, spec_name: str) -> dict[str, Any]:
	normalized_spec = spec_name.strip().upper().replace("SPEC_", "")

	n_total = int(len(dataset_df))
	n_low = int((dataset_df["zone"] == "LOW_NODE").sum())
	n_high = int((dataset_df["zone"] == "HIGH_NODE").sum())
	n_neutral = int((dataset_df["zone"] == "NEUTRAL").sum())

	main = dataset_df[dataset_df["zone"].isin(["LOW_NODE", "HIGH_NODE"])].copy()
	low_vol = main.loc[main["zone"] == "LOW_NODE", "forward_realized_vol"].astype(float)
	high_vol = main.loc[main["zone"] == "HIGH_NODE", "forward_realized_vol"].astype(float)
	low_range = main.loc[main["zone"] == "LOW_NODE", "forward_range"].astype(float)
	high_range = main.loc[main["zone"] == "HIGH_NODE", "forward_range"].astype(float)

	insufficient = len(low_vol) < MIN_SAMPLES_PER_GROUP or len(high_vol) < MIN_SAMPLES_PER_GROUP
	if insufficient:
		reason = (
			"Insufficient samples for LOW_NODE/HIGH_NODE comparison "
			f"(n_low_node={len(low_vol)}, n_high_node={len(high_vol)}, min_required={MIN_SAMPLES_PER_GROUP})"
		)
		return {
			"spec_name": normalized_spec,
			"samples": {
				"n_total": n_total,
				"n_low_node": n_low,
				"n_high_node": n_high,
				"n_neutral": n_neutral,
			},
			"forward_vol_test": {
				"u_stat": None,
				"pvalue": None,
				"mean_low": _to_float_or_none(float(low_vol.mean())) if len(low_vol) > 0 else None,
				"mean_high": _to_float_or_none(float(high_vol.mean())) if len(high_vol) > 0 else None,
				"ratio_low_high": None,
			},
			"forward_range_diag": {
				"mean_low": _to_float_or_none(float(low_range.mean())) if len(low_range) > 0 else None,
				"mean_high": _to_float_or_none(float(high_range.mean())) if len(high_range) > 0 else None,
				"ratio_low_high": None,
			},
			"verdict": "INSUFFICIENT_SAMPLES",
			"reason": reason,
		}

	u_stat, pvalue = mannwhitneyu(low_vol, high_vol, alternative="greater")
	mean_low = float(low_vol.mean())
	mean_high = float(high_vol.mean())
	median_low = float(low_vol.median())
	median_high = float(high_vol.median())
	ratio = _safe_ratio(mean_low, mean_high)

	mean_low_range = float(low_range.mean())
	mean_high_range = float(high_range.mean())
	ratio_range = _safe_ratio(mean_low_range, mean_high_range)

	if pvalue < ALPHA and mean_low > mean_high and ratio > PASS_RATIO:
		verdict = "PASS"
		reason = "pvalue < 0.05, mean_low > mean_high, ratio > 1.10"
	elif pvalue > ALPHA or ratio < FAIL_RATIO:
		verdict = "FAIL"
		reason = "pvalue > 0.05 or ratio < 1.00"
	else:
		verdict = "BORDERLINE"
		reason = "0.05 <= pvalue < 0.10 or 1.00 <= ratio < 1.10"

	return {
		"spec_name": normalized_spec,
		"samples": {
			"n_total": n_total,
			"n_low_node": n_low,
			"n_high_node": n_high,
			"n_neutral": n_neutral,
		},
		"forward_vol_test": {
			"u_stat": float(u_stat),
			"pvalue": float(pvalue),
			"mean_low": mean_low,
			"mean_high": mean_high,
			"median_low": median_low,
			"median_high": median_high,
			"ratio_low_high": ratio,
		},
		"forward_range_diag": {
			"mean_low": mean_low_range,
			"mean_high": mean_high_range,
			"ratio_low_high": ratio_range,
		},
		"verdict": verdict,
		"reason": reason,
	}
