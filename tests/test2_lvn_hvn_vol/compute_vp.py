from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


LOGGER = logging.getLogger(__name__)


def _build_price_bins_from_arrays(
	low_values: np.ndarray,
	high_values: np.ndarray,
	close_values: np.ndarray,
	volume_values: np.ndarray,
	n_bins: int = 100,
) -> dict[str, Any]:
	window_low = float(np.min(low_values))
	window_high = float(np.max(high_values))

	if not np.isfinite(window_low) or not np.isfinite(window_high):
		raise ValueError("Non-finite price bounds in VP window")

	price_span = window_high - window_low
	if price_span <= 0:
		price_span = 1e-9
		window_high = window_low + price_span

	bin_width = price_span / n_bins
	bin_edges = window_low + np.arange(n_bins + 1, dtype=np.float64) * bin_width
	bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

	idx = ((close_values - window_low) / bin_width).astype(np.int64)
	idx = np.clip(idx, 0, n_bins - 1)
	vol_per_bin = np.bincount(idx, weights=volume_values, minlength=n_bins).astype(np.float64)

	median_bin_vol = float(np.median(vol_per_bin))
	poc_idx = int(np.argmax(vol_per_bin))
	poc_price = float(bin_centers[poc_idx])

	return {
		"bin_edges": bin_edges,
		"bin_centers": bin_centers,
		"vol_per_bin": vol_per_bin,
		"median_bin_vol": median_bin_vol,
		"poc_price": poc_price,
		"window_low": window_low,
		"window_high": window_high,
		"bin_width": bin_width,
	}


def build_price_bins(window_df: pd.DataFrame, n_bins: int = 100) -> dict[str, Any]:
	"""Build Volume Profile snapshot for one rolling window.

	Expected columns: high, low, close, volume.
	"""
	required_cols = {"high", "low", "close", "volume"}
	missing = required_cols.difference(window_df.columns)
	if missing:
		raise ValueError(f"window_df missing columns: {sorted(missing)}")
	if window_df.empty:
		raise ValueError("window_df must not be empty")

	return _build_price_bins_from_arrays(
		low_values=window_df["low"].to_numpy(dtype=np.float64),
		high_values=window_df["high"].to_numpy(dtype=np.float64),
		close_values=window_df["close"].to_numpy(dtype=np.float64),
		volume_values=window_df["volume"].to_numpy(dtype=np.float64),
		n_bins=n_bins,
	)


def _bin_idx_at_price(price: float, vp_snapshot: dict[str, Any]) -> int:
	window_low = float(vp_snapshot["window_low"])
	bin_width = float(vp_snapshot["bin_width"])
	n_bins = int(len(vp_snapshot["vol_per_bin"]))
	idx = int((price - window_low) / bin_width)
	return int(np.clip(idx, 0, n_bins - 1))


def classify_zone(
	price: float,
	vp_snapshot: dict[str, Any],
	lvn_mult: float = 0.3,
	hvn_mult: float = 1.0,
) -> str:
	"""Classify current price location into LVN/HVN/NEUTRAL."""
	median_bin_vol = float(vp_snapshot["median_bin_vol"])
	vol_per_bin = np.asarray(vp_snapshot["vol_per_bin"], dtype=np.float64)
	idx = _bin_idx_at_price(price, vp_snapshot)
	bin_vol = float(vol_per_bin[idx])

	if bin_vol < lvn_mult * median_bin_vol:
		return "LVN"
	if bin_vol > hvn_mult * median_bin_vol:
		return "HVN"
	return "NEUTRAL"


def _classify_zone_with_bin_vol(
	price: float,
	vp_snapshot: dict[str, Any],
	lvn_mult: float = 0.3,
	hvn_mult: float = 1.0,
) -> tuple[str, float]:
	median_bin_vol = float(vp_snapshot["median_bin_vol"])
	vol_per_bin = np.asarray(vp_snapshot["vol_per_bin"], dtype=np.float64)
	idx = _bin_idx_at_price(price, vp_snapshot)
	bin_vol = float(vol_per_bin[idx])

	if bin_vol < lvn_mult * median_bin_vol:
		return "LVN", bin_vol
	if bin_vol > hvn_mult * median_bin_vol:
		return "HVN", bin_vol
	return "NEUTRAL", bin_vol


def _compute_forward_metrics_from_arrays(
	close_values: np.ndarray,
	high_values: np.ndarray,
	low_values: np.ndarray,
	idx: int,
	forward_bars: int = 3,
) -> tuple[float, float]:
	n = len(close_values)
	end_idx = idx + 1 + forward_bars
	if end_idx > n:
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


def compute_forward_metrics(
	df: pd.DataFrame,
	idx: int,
	forward_bars: int = 3,
) -> tuple[float, float]:
	"""Compute forward realized volatility and forward range from an index."""
	required_cols = {"close", "high", "low"}
	missing = required_cols.difference(df.columns)
	if missing:
		raise ValueError(f"df missing columns: {sorted(missing)}")

	return _compute_forward_metrics_from_arrays(
		close_values=df["close"].to_numpy(dtype=np.float64),
		high_values=df["high"].to_numpy(dtype=np.float64),
		low_values=df["low"].to_numpy(dtype=np.float64),
		idx=idx,
		forward_bars=forward_bars,
	)


def build_test2_dataset(
	klines_df: pd.DataFrame,
	vp_hours: int = 72,
	n_bins: int = 100,
	forward_bars: int = 3,
) -> pd.DataFrame:
	"""Build full dataset for Test 2 zone-vs-forward-metrics analysis."""
	required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
	missing = required_cols.difference(klines_df.columns)
	if missing:
		raise ValueError(f"klines_df missing columns: {sorted(missing)}")

	df = klines_df.copy().sort_values("timestamp").reset_index(drop=True)
	df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

	if len(df) < 2:
		return pd.DataFrame(
			columns=[
				"timestamp",
				"close",
				"zone",
				"forward_realized_vol",
				"forward_range",
				"window_low",
				"window_high",
				"median_bin_vol",
				"bin_vol_at_price",
			]
		)

	bar_minutes = float((df.loc[1, "timestamp"] - df.loc[0, "timestamp"]).total_seconds() / 60.0)
	if bar_minutes <= 0:
		raise ValueError("Invalid/non-increasing timestamps in klines_df")

	window_bars = int(round((vp_hours * 60.0) / bar_minutes))
	if window_bars < 2:
		raise ValueError("vp_hours too small for inferred bar interval")

	close_values = df["close"].to_numpy(dtype=np.float64)
	high_values = df["high"].to_numpy(dtype=np.float64)
	low_values = df["low"].to_numpy(dtype=np.float64)
	volume_values = df["volume"].to_numpy(dtype=np.float64)
	timestamps = df["timestamp"].to_numpy()

	records: list[dict[str, Any]] = []
	start_idx = window_bars - 1
	last_idx = len(df) - forward_bars - 1
	if last_idx < start_idx:
		return pd.DataFrame()

	for idx in tqdm(range(start_idx, last_idx + 1), desc="Building Test2 dataset", unit="row"):
		w_start = idx - window_bars + 1
		w_end = idx + 1

		vp_snapshot = _build_price_bins_from_arrays(
			low_values=low_values[w_start:w_end],
			high_values=high_values[w_start:w_end],
			close_values=close_values[w_start:w_end],
			volume_values=volume_values[w_start:w_end],
			n_bins=n_bins,
		)

		price_now = float(close_values[idx])
		zone, bin_vol_at_price = _classify_zone_with_bin_vol(
			price=price_now,
			vp_snapshot=vp_snapshot,
			lvn_mult=0.3,
			hvn_mult=1.0,
		)
		forward_realized_vol, forward_range = _compute_forward_metrics_from_arrays(
			close_values=close_values,
			high_values=high_values,
			low_values=low_values,
			idx=idx,
			forward_bars=forward_bars,
		)

		records.append(
			{
				"timestamp": pd.Timestamp(timestamps[idx]),
				"close": price_now,
				"zone": zone,
				"forward_realized_vol": forward_realized_vol,
				"forward_range": forward_range,
				"window_low": float(vp_snapshot["window_low"]),
				"window_high": float(vp_snapshot["window_high"]),
				"median_bin_vol": float(vp_snapshot["median_bin_vol"]),
				"bin_vol_at_price": float(bin_vol_at_price),
			}
		)

	result = pd.DataFrame(records)
	result = result.dropna(subset=["forward_realized_vol", "forward_range"])
	LOGGER.info("Built Test2 dataset with %s rows.", f"{len(result):,}")
	return result
