from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd


def _build_vp_snapshot_from_arrays(
	low_values: np.ndarray,
	high_values: np.ndarray,
	close_values: np.ndarray,
	volume_values: np.ndarray,
	n_bins: int = 100,
) -> dict[str, Any]:
	window_low = float(np.min(low_values))
	window_high = float(np.max(high_values))
	if not np.isfinite(window_low) or not np.isfinite(window_high):
		raise ValueError("Non-finite window bounds for VP snapshot")

	if window_high <= window_low:
		window_high = window_low + 1e-9

	bin_edges = np.linspace(window_low, window_high, n_bins + 1, dtype=np.float64)
	bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

	idx = np.searchsorted(bin_edges, close_values, side="right") - 1
	idx = np.clip(idx, 0, n_bins - 1)
	vol_per_bin = np.bincount(idx, weights=volume_values, minlength=n_bins).astype(np.float64)

	q20_vol = float(np.quantile(vol_per_bin, 0.20))
	q80_vol = float(np.quantile(vol_per_bin, 0.80))
	median_vol = float(np.median(vol_per_bin))

	return {
		"bin_edges": bin_edges,
		"bin_centers": bin_centers,
		"vol_per_bin": vol_per_bin,
		"q20_vol": q20_vol,
		"q80_vol": q80_vol,
		"median_vol": median_vol,
		"window_low": window_low,
		"window_high": window_high,
	}


def build_vp_snapshot(window_df: pd.DataFrame, n_bins: int = 100) -> dict[str, Any]:
	"""Build one VP snapshot from a window DataFrame.

	Required columns: high, low, close, volume.
	"""
	required = {"high", "low", "close", "volume"}
	missing = required.difference(window_df.columns)
	if missing:
		raise ValueError(f"window_df missing columns: {sorted(missing)}")
	if window_df.empty:
		raise ValueError("window_df must not be empty")

	return _build_vp_snapshot_from_arrays(
		low_values=window_df["low"].to_numpy(dtype=np.float64),
		high_values=window_df["high"].to_numpy(dtype=np.float64),
		close_values=window_df["close"].to_numpy(dtype=np.float64),
		volume_values=window_df["volume"].to_numpy(dtype=np.float64),
		n_bins=n_bins,
	)


def _bin_idx_at_price(price: float, vp_snapshot: dict[str, Any]) -> int:
	bin_edges = np.asarray(vp_snapshot["bin_edges"], dtype=np.float64)
	n_bins = len(bin_edges) - 1
	idx = int(np.searchsorted(bin_edges, price, side="right") - 1)
	return int(np.clip(idx, 0, n_bins - 1))


def classify_zone_percentile(price: float, vp_snapshot: dict[str, Any]) -> str:
	"""Classify LOW_NODE/HIGH_NODE/NEUTRAL using q20 and q80 bin-volume thresholds."""
	vol_per_bin = np.asarray(vp_snapshot["vol_per_bin"], dtype=np.float64)
	q20_vol = float(vp_snapshot["q20_vol"])
	q80_vol = float(vp_snapshot["q80_vol"])

	idx = _bin_idx_at_price(price, vp_snapshot)
	bin_vol = float(vol_per_bin[idx])

	is_low = bin_vol <= q20_vol
	is_high = bin_vol >= q80_vol
	if is_low and is_high:
		return "NEUTRAL"
	if is_low:
		return "LOW_NODE"
	if is_high:
		return "HIGH_NODE"
	return "NEUTRAL"


def zone_and_binvol_percentile(price: float, vp_snapshot: dict[str, Any]) -> tuple[str, float]:
	vol_per_bin = np.asarray(vp_snapshot["vol_per_bin"], dtype=np.float64)
	q20_vol = float(vp_snapshot["q20_vol"])
	q80_vol = float(vp_snapshot["q80_vol"])
	idx = _bin_idx_at_price(price, vp_snapshot)
	bin_vol = float(vol_per_bin[idx])

	is_low = bin_vol <= q20_vol
	is_high = bin_vol >= q80_vol
	if is_low and is_high:
		return "NEUTRAL", bin_vol
	if is_low:
		return "LOW_NODE", bin_vol
	if is_high:
		return "HIGH_NODE", bin_vol
	return "NEUTRAL", bin_vol


def iter_rolling_windows(df: pd.DataFrame, hours: int) -> Iterator[tuple[int, int, int]]:
	"""Yield (idx, start_idx, end_idx_exclusive) for rolling windows of fixed hour length."""
	if "timestamp" not in df.columns:
		raise ValueError("df must include timestamp column")
	if len(df) < 2:
		return

	ts = pd.to_datetime(df["timestamp"], utc=True)
	bar_minutes = float((ts.iloc[1] - ts.iloc[0]).total_seconds() / 60.0)
	if bar_minutes <= 0:
		raise ValueError("Invalid/non-increasing timestamps")

	window_bars = int(round((hours * 60.0) / bar_minutes))
	if window_bars < 2:
		raise ValueError("hours too small for inferred bar interval")

	for idx in range(window_bars - 1, len(df)):
		start_idx = idx - window_bars + 1
		yield idx, start_idx, idx + 1


def iter_weekly_anchor_windows(df: pd.DataFrame) -> Iterator[tuple[int, int, int]]:
	"""Yield (idx, start_idx, end_idx_exclusive) with deterministic weekly UTC anchors.

	Anchor reset uses Monday 00:00 UTC as week start.
	"""
	if "timestamp" not in df.columns:
		raise ValueError("df must include timestamp column")
	if len(df) == 0:
		return

	ts = pd.to_datetime(df["timestamp"], utc=True)
	week_start = (ts - pd.to_timedelta(ts.dt.weekday, unit="D")).dt.floor("D")

	first_idx_for_anchor: dict[pd.Timestamp, int] = {}
	for idx, anchor in enumerate(week_start):
		anchor_ts = pd.Timestamp(anchor)
		if anchor_ts not in first_idx_for_anchor:
			first_idx_for_anchor[anchor_ts] = idx
		start_idx = first_idx_for_anchor[anchor_ts]
		yield idx, start_idx, idx + 1
