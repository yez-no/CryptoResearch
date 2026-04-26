from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
_FILENAME_PATTERN = re.compile(r"^BTCUSDT_aggtrades_(\d{4}-\d{2}-\d{2})\.csv$")


def _parse_date(value: str) -> date:
	return datetime.strptime(value, "%Y-%m-%d").date()


def load_aggtrades(data_dir: str | Path, start_date: str, end_date: str) -> pd.DataFrame:
	"""Load aggTrades CSV files in a date range into a single DataFrame.

	Returns a DataFrame indexed by UTC timestamp with columns:
	price, qty, is_buyer_maker, trade_id
	"""
	base_dir = Path(data_dir)
	if not base_dir.exists():
		raise FileNotFoundError(f"aggTrades directory does not exist: {base_dir}")

	start = _parse_date(start_date)
	end = _parse_date(end_date)
	if start > end:
		raise ValueError("start_date must be <= end_date")

	frames: list[pd.DataFrame] = []
	for path in sorted(base_dir.glob("BTCUSDT_aggtrades_*.csv")):
		match = _FILENAME_PATTERN.match(path.name)
		if not match:
			continue
		file_day = datetime.strptime(match.group(1), "%Y-%m-%d").date()
		if file_day < start or file_day > end:
			continue

		day_df = pd.read_csv(path)
		if day_df.empty:
			LOGGER.warning("Skipping empty file: %s", path.name)
			continue

		day_df["timestamp"] = pd.to_datetime(day_df["timestamp_ms"], unit="ms", utc=True)
		day_df["price"] = day_df["price"].astype("float64")
		day_df["qty"] = day_df["qty"].astype("float64")
		day_df["is_buyer_maker"] = day_df["is_buyer_maker"].astype("bool")
		day_df["trade_id"] = day_df["trade_id"].astype("int64")

		day_df = day_df[["timestamp", "price", "qty", "is_buyer_maker", "trade_id"]]
		frames.append(day_df)

	if not frames:
		raise ValueError(
			f"No aggTrades CSV files found in range {start_date} to {end_date} under {base_dir}"
		)

	trades_df = pd.concat(frames, ignore_index=True)
	trades_df = trades_df.sort_values(["timestamp", "trade_id"]).set_index("timestamp")

	if trades_df["qty"].isna().any():
		raise ValueError("Found NaN values in qty column")
	if trades_df["is_buyer_maker"].isna().any():
		raise ValueError("Found NaN values in is_buyer_maker column")
	if not trades_df.index.is_monotonic_increasing:
		raise ValueError("Timestamp index is not monotonically increasing")

	LOGGER.info("Loaded %s trades from %s to %s.", f"{len(trades_df):,}", start_date, end_date)
	return trades_df


def compute_ofi_windows(trades_df: pd.DataFrame, window: str = "15min") -> pd.Series:
	"""Compute normalized OFI per fixed-time window.

	OFI = (buy_qty - sell_qty) / (buy_qty + sell_qty)
	where buy_qty is taker buy volume (is_buyer_maker == False)
	and sell_qty is taker sell volume (is_buyer_maker == True).
	"""
	if trades_df.empty:
		return pd.Series(dtype="float64", name="ofi")

	if not isinstance(trades_df.index, pd.DatetimeIndex):
		raise TypeError("trades_df must use DatetimeIndex")
	if trades_df.index.tz is None:
		raise ValueError("trades_df index must be timezone-aware (UTC)")

	if "qty" not in trades_df.columns or "is_buyer_maker" not in trades_df.columns:
		raise ValueError("trades_df must contain qty and is_buyer_maker columns")

	trades_df = trades_df.sort_index()
	resample_kwargs = {"rule": window, "label": "left", "closed": "left"}

	buy_qty = (
		trades_df.loc[~trades_df["is_buyer_maker"], "qty"]
		.resample(**resample_kwargs)
		.sum()
	)
	sell_qty = (
		trades_df.loc[trades_df["is_buyer_maker"], "qty"]
		.resample(**resample_kwargs)
		.sum()
	)

	total_volume = buy_qty.add(sell_qty, fill_value=0.0)
	ofi = (buy_qty.fillna(0.0) - sell_qty.fillna(0.0)) / total_volume.replace(0.0, np.nan)
	ofi.name = "ofi"
	ofi = ofi.dropna()

	if ofi.empty:
		return ofi

	window_td = pd.to_timedelta(window)
	min_complete_span = timedelta(minutes=14)
	first_ts = trades_df.index.min()
	last_ts = trades_df.index.max()

	def is_complete_window(start_ts: pd.Timestamp) -> bool:
		left = max(start_ts, first_ts)
		right = min(start_ts + window_td, last_ts)
		return (right - left) >= min_complete_span

	complete_mask = ofi.index.map(is_complete_window)
	ofi = ofi[complete_mask]
	return ofi


def validate_ofi_series(ofi_series: pd.Series, min_samples: int = 5000) -> bool:
	"""Validate OFI series constraints and log summary statistics."""
	if not isinstance(ofi_series, pd.Series):
		raise TypeError("ofi_series must be a pandas Series")
	if len(ofi_series) < min_samples:
		raise ValueError(
			f"Insufficient OFI samples: {len(ofi_series)} < required {min_samples}"
		)
	if not isinstance(ofi_series.index, pd.DatetimeIndex):
		raise TypeError("ofi_series index must be DatetimeIndex")
	if ofi_series.index.tz is None or str(ofi_series.index.tz) != "UTC":
		raise ValueError("ofi_series index must use UTC timezone")
	if ofi_series.isna().any():
		raise ValueError("ofi_series contains NaN values")

	min_val = float(ofi_series.min())
	max_val = float(ofi_series.max())
	if min_val < -1.0 or max_val > 1.0:
		raise ValueError("ofi_series values must stay in range [-1.0, 1.0]")

	LOGGER.info(
		"OFI validated: n=%s mean=%.6f std=%.6f min=%.6f max=%.6f",
		f"{len(ofi_series):,}",
		float(ofi_series.mean()),
		float(ofi_series.std()),
		min_val,
		max_val,
	)
	return True


def save_ofi_series(ofi_series: pd.Series, save_path: str | Path) -> None:
	"""Persist OFI series to CSV with timestamp and ofi columns."""
	output = Path(save_path)
	output.parent.mkdir(parents=True, exist_ok=True)

	out_df = ofi_series.rename("ofi").to_frame()
	out_df.index.name = "timestamp"
	out_df.to_csv(output)
	LOGGER.info("Saved OFI series to %s (%s rows).", output, f"{len(out_df):,}")
