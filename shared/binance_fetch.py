from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests import Response
from requests.exceptions import HTTPError
from requests.exceptions import SSLError
from tqdm import tqdm
import urllib3


LOGGER = logging.getLogger(__name__)
BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"
BINANCE_SPOT_BASE_URL = "https://api.binance.com"
BINANCE_ARCHIVE_BASE_URL = "https://data.binance.vision"


def _iter_dates(start: date, end: date) -> Iterable[date]:
	current = start
	while current <= end:
		yield current
		current += timedelta(days=1)


def _to_ms(ts: datetime) -> int:
	return int(ts.timestamp() * 1000)


def _interval_to_milliseconds(interval: str) -> int:
	unit = interval[-1]
	value = int(interval[:-1])
	if unit == "m":
		return value * 60 * 1000
	if unit == "h":
		return value * 60 * 60 * 1000
	if unit == "d":
		return value * 24 * 60 * 60 * 1000
	if unit == "w":
		return value * 7 * 24 * 60 * 60 * 1000
	raise ValueError(f"Unsupported interval: {interval}")


def _request_with_retries(
	session: requests.Session,
	url: str,
	params: dict,
	max_retries: int = 8,
	timeout_seconds: int = 30,
) -> Response:
	verify_ssl = True
	insecure_warned = False
	for attempt in range(max_retries):
		try:
			response = session.get(
				url,
				params=params,
				timeout=timeout_seconds,
				verify=verify_ssl,
			)
			if response.status_code == 429:
				wait_s = min(2 ** attempt, 60)
				LOGGER.warning(
					"Rate limited by Binance (429). Waiting %.1fs before retry.",
					wait_s,
				)
				time.sleep(wait_s)
				continue

			url_lower = (response.url or "").lower()
			body_lower = response.text.lower() if response.text else ""
			if "internet-positif.info" in url_lower or "internet positif" in body_lower:
				raise RuntimeError(
					"Network policy is blocking Binance API access (internet-positif intercept detected)."
				)

			if 400 <= response.status_code < 500:
				response.raise_for_status()

			if 500 <= response.status_code < 600:
				wait_s = min(2 ** attempt, 60)
				LOGGER.warning(
					"Server error %s from Binance. Waiting %.1fs before retry.",
					response.status_code,
					wait_s,
				)
				time.sleep(wait_s)
				continue

			response.raise_for_status()
			return response
		except SSLError as exc:
			if verify_ssl:
				verify_ssl = False
				if not insecure_warned:
					urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
					insecure_warned = True
				LOGGER.warning(
					"SSL verification failed for Binance endpoint. Retrying with verify=False for this request session."
				)
				continue
			if attempt == max_retries - 1:
				raise
			wait_s = min(2 ** attempt, 60)
			LOGGER.warning("SSL request failed (%s). Retrying in %.1fs.", exc, wait_s)
			time.sleep(wait_s)
		except HTTPError as exc:
			status = exc.response.status_code if exc.response is not None else None
			if status is not None and 400 <= status < 500 and status != 429:
				raise
			if attempt == max_retries - 1:
				raise
			wait_s = min(2 ** attempt, 60)
			LOGGER.warning("HTTP error (%s). Retrying in %.1fs.", exc, wait_s)
			time.sleep(wait_s)
		except requests.RequestException as exc:
			if attempt == max_retries - 1:
				raise
			wait_s = min(2 ** attempt, 60)
			LOGGER.warning("Request failed (%s). Retrying in %.1fs.", exc, wait_s)
			time.sleep(wait_s)

	raise RuntimeError("Request retries exhausted unexpectedly.")


def _fetch_aggtrades_day_archive(
	session: requests.Session,
	symbol: str,
	day: date,
) -> pd.DataFrame:
	archive_url = (
		f"{BINANCE_ARCHIVE_BASE_URL}/data/futures/um/daily/aggTrades/"
		f"{symbol}/{symbol}-aggTrades-{day.isoformat()}.zip"
	)
	LOGGER.info("Using archive fallback for %s (%s)", day.isoformat(), archive_url)

	response = _request_with_retries(
		session=session,
		url=archive_url,
		params={},
		max_retries=3,
		timeout_seconds=60,
	)

	zip_bytes = response.content
	with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
		entry_names = zf.namelist()
		if not entry_names:
			raise ValueError(f"Archive is empty for {day.isoformat()}")

		csv_bytes = zf.read(entry_names[0])

	expected_columns = [
		"agg_trade_id",
		"price",
		"quantity",
		"first_trade_id",
		"last_trade_id",
		"transact_time",
		"is_buyer_maker",
	]

	archive_df = pd.read_csv(io.BytesIO(csv_bytes))
	if "agg_trade_id" not in archive_df.columns:
		archive_df = pd.read_csv(
			io.BytesIO(csv_bytes),
			header=None,
			names=expected_columns,
		)

	for col in ["agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker"]:
		if col not in archive_df.columns:
			raise ValueError(f"Archive CSV missing expected column '{col}' for {day}")

	day_df = pd.DataFrame(
		{
			"timestamp_ms": archive_df["transact_time"].astype("int64"),
			"price": archive_df["price"].astype("float64"),
			"qty": archive_df["quantity"].astype("float64"),
			"is_buyer_maker": archive_df["is_buyer_maker"].astype("bool"),
			"trade_id": archive_df["agg_trade_id"].astype("int64"),
		}
	)

	day_df = day_df.drop_duplicates(subset=["trade_id"]).sort_values(
		["timestamp_ms", "trade_id"]
	)
	return day_df


def _next_month_start(day: date) -> date:
	if day.month == 12:
		return date(day.year + 1, 1, 1)
	return date(day.year, day.month + 1, 1)


def _month_last_day(day: date) -> date:
	return _next_month_start(day) - timedelta(days=1)


def _infer_epoch_unit(epoch_values: pd.Series) -> str:
	values = pd.to_numeric(epoch_values, errors="coerce").dropna()
	if values.empty:
		return "ms"

	max_abs = float(values.abs().max())
	if max_abs >= 1e17:
		return "ns"
	if max_abs >= 1e14:
		return "us"
	return "ms"


def _timestamp_to_epoch_ms(series: pd.Series) -> pd.Series:
	raw = series.astype("int64")
	if len(raw) == 0:
		return raw

	max_abs = int(raw.abs().max())
	if max_abs >= 10**17:
		return raw // 1_000_000
	if max_abs >= 10**14:
		return raw // 1_000
	return raw


def _parse_klines_archive_zip(zip_bytes: bytes) -> pd.DataFrame:
	with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
		entry_names = zf.namelist()
		if not entry_names:
			raise ValueError("Klines archive zip is empty")
		csv_bytes = zf.read(entry_names[0])

	df = pd.read_csv(io.BytesIO(csv_bytes), header=None)
	if df.empty:
		return pd.DataFrame(
			columns=[
				"timestamp",
				"open",
				"high",
				"low",
				"close",
				"volume",
				"quote_volume",
				"trade_count",
			]
		)

	if df.shape[1] < 9:
		raise ValueError(f"Unexpected klines archive columns: {df.shape[1]}")

	open_time = pd.to_numeric(df.iloc[:, 0], errors="coerce")
	open_price = pd.to_numeric(df.iloc[:, 1], errors="coerce")
	high_price = pd.to_numeric(df.iloc[:, 2], errors="coerce")
	low_price = pd.to_numeric(df.iloc[:, 3], errors="coerce")
	close_price = pd.to_numeric(df.iloc[:, 4], errors="coerce")
	volume = pd.to_numeric(df.iloc[:, 5], errors="coerce")
	quote_volume = pd.to_numeric(df.iloc[:, 7], errors="coerce")
	trade_count = pd.to_numeric(df.iloc[:, 8], errors="coerce")

	valid_mask = (
		open_time.notna()
		& open_price.notna()
		& high_price.notna()
		& low_price.notna()
		& close_price.notna()
		& volume.notna()
		& quote_volume.notna()
		& trade_count.notna()
	)

	if not valid_mask.any():
		return pd.DataFrame(
			columns=[
				"timestamp",
				"open",
				"high",
				"low",
				"close",
				"volume",
				"quote_volume",
				"trade_count",
			]
		)

	open_time_valid = open_time[valid_mask].astype("int64")
	time_unit = _infer_epoch_unit(open_time_valid)
	timestamps = pd.to_datetime(open_time_valid, unit=time_unit, utc=True, errors="coerce")
	timestamp_valid = timestamps.notna()

	if not timestamp_valid.any():
		return pd.DataFrame(
			columns=[
				"timestamp",
				"open",
				"high",
				"low",
				"close",
				"volume",
				"quote_volume",
				"trade_count",
			]
		)

	open_price_valid = open_price[valid_mask]
	high_price_valid = high_price[valid_mask]
	low_price_valid = low_price[valid_mask]
	close_price_valid = close_price[valid_mask]
	volume_valid = volume[valid_mask]
	quote_volume_valid = quote_volume[valid_mask]
	trade_count_valid = trade_count[valid_mask]

	parsed = pd.DataFrame(
		{
			"timestamp": timestamps[timestamp_valid],
			"open": open_price_valid[timestamp_valid].astype("float64"),
			"high": high_price_valid[timestamp_valid].astype("float64"),
			"low": low_price_valid[timestamp_valid].astype("float64"),
			"close": close_price_valid[timestamp_valid].astype("float64"),
			"volume": volume_valid[timestamp_valid].astype("float64"),
			"quote_volume": quote_volume_valid[timestamp_valid].astype("float64"),
			"trade_count": trade_count_valid[timestamp_valid].astype("int64"),
		}
	)
	return parsed


def _fetch_klines_archive(
	session: requests.Session,
	symbol: str,
	interval: str,
	start: datetime,
	end_exclusive: datetime,
) -> list[dict]:
	start_day = start.date()
	end_day = (end_exclusive - timedelta(milliseconds=1)).date()
	start_ms = _to_ms(start)
	end_ms = _to_ms(end_exclusive)

	pieces: list[pd.DataFrame] = []
	current_day = start_day

	with tqdm(desc="Fetching klines archive", unit="chunk") as pbar:
		while current_day <= end_day:
			month_first = date(current_day.year, current_day.month, 1)
			month_last = _month_last_day(month_first)

			if current_day == month_first and month_last <= end_day:
				year_month = f"{month_first.year:04d}-{month_first.month:02d}"
				monthly_url = (
					f"{BINANCE_ARCHIVE_BASE_URL}/data/futures/um/monthly/klines/"
					f"{symbol}/{interval}/{symbol}-{interval}-{year_month}.zip"
				)
				try:
					response = _request_with_retries(
						session=session,
						url=monthly_url,
						params={},
						max_retries=3,
						timeout_seconds=60,
					)
					monthly_df = _parse_klines_archive_zip(response.content)
					pieces.append(monthly_df)
					LOGGER.info("Loaded monthly klines archive %s", year_month)
					tmp_next = _next_month_start(month_first)
					current_day = tmp_next
					pbar.update(1)
					continue
				except Exception as exc:  # noqa: BLE001
					LOGGER.warning(
						"Monthly klines archive failed for %s (%s). Falling back to daily.",
						year_month,
						exc,
					)

			day_str = current_day.isoformat()
			daily_url = (
				f"{BINANCE_ARCHIVE_BASE_URL}/data/futures/um/daily/klines/"
				f"{symbol}/{interval}/{symbol}-{interval}-{day_str}.zip"
			)
			try:
				response = _request_with_retries(
					session=session,
					url=daily_url,
					params={},
					max_retries=3,
					timeout_seconds=60,
				)
				daily_df = _parse_klines_archive_zip(response.content)
				pieces.append(daily_df)
			except Exception as exc:  # noqa: BLE001
				LOGGER.warning("Daily klines archive missing/fail for %s (%s)", day_str, exc)

			current_day += timedelta(days=1)
			pbar.update(1)

	if not pieces:
		return []

	archive_df = pd.concat(pieces, ignore_index=True)
	archive_df = archive_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
	timestamp_ms = _timestamp_to_epoch_ms(archive_df["timestamp"])
	archive_df = archive_df[
		(timestamp_ms >= start_ms)
		& (timestamp_ms < end_ms)
	]

	if archive_df.empty:
		return []

	return archive_df.to_dict(orient="records")


def _fetch_spot_klines_archive(
	session: requests.Session,
	symbol: str,
	interval: str,
	start: datetime,
	end_exclusive: datetime,
) -> list[dict]:
	start_day = start.date()
	end_day = (end_exclusive - timedelta(milliseconds=1)).date()
	start_ms = _to_ms(start)
	end_ms = _to_ms(end_exclusive)

	pieces: list[pd.DataFrame] = []
	current_day = start_day

	with tqdm(desc="Fetching spot klines archive", unit="chunk") as pbar:
		while current_day <= end_day:
			month_first = date(current_day.year, current_day.month, 1)
			month_last = _month_last_day(month_first)

			if current_day == month_first and month_last <= end_day:
				year_month = f"{month_first.year:04d}-{month_first.month:02d}"
				monthly_url = (
					f"{BINANCE_ARCHIVE_BASE_URL}/data/spot/monthly/klines/"
					f"{symbol}/{interval}/{symbol}-{interval}-{year_month}.zip"
				)
				try:
					response = _request_with_retries(
						session=session,
						url=monthly_url,
						params={},
						max_retries=3,
						timeout_seconds=60,
					)
					monthly_df = _parse_klines_archive_zip(response.content)
					pieces.append(monthly_df)
					LOGGER.info("Loaded monthly spot klines archive %s", year_month)
					tmp_next = _next_month_start(month_first)
					current_day = tmp_next
					pbar.update(1)
					continue
				except Exception as exc:  # noqa: BLE001
					LOGGER.warning(
						"Monthly spot klines archive failed for %s (%s). Falling back to daily.",
						year_month,
						exc,
					)

			day_str = current_day.isoformat()
			daily_url = (
				f"{BINANCE_ARCHIVE_BASE_URL}/data/spot/daily/klines/"
				f"{symbol}/{interval}/{symbol}-{interval}-{day_str}.zip"
			)
			try:
				response = _request_with_retries(
					session=session,
					url=daily_url,
					params={},
					max_retries=3,
					timeout_seconds=60,
				)
				daily_df = _parse_klines_archive_zip(response.content)
				pieces.append(daily_df)
			except Exception as exc:  # noqa: BLE001
				LOGGER.warning("Daily spot klines archive missing/fail for %s (%s)", day_str, exc)

			current_day += timedelta(days=1)
			pbar.update(1)

	if not pieces:
		return []

	archive_df = pd.concat(pieces, ignore_index=True)
	archive_df = archive_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
	timestamp_ms = _timestamp_to_epoch_ms(archive_df["timestamp"])
	archive_df = archive_df[
		(timestamp_ms >= start_ms)
		& (timestamp_ms < end_ms)
	]

	if archive_df.empty:
		return []

	return archive_df.to_dict(orient="records")


def fetch_aggtrades(
	symbol: str,
	start_date: str,
	end_date: str,
	save_dir: str | Path,
	chunk_days: int = 1,
) -> None:
	"""Fetch Binance futures aggTrades and save one CSV per day.

	CSV output columns:
	- timestamp_ms
	- price
	- qty
	- is_buyer_maker
	- trade_id
	"""
	if chunk_days < 1:
		raise ValueError("chunk_days must be >= 1")

	save_path = Path(save_dir)
	save_path.mkdir(parents=True, exist_ok=True)

	start = datetime.strptime(start_date, "%Y-%m-%d").date()
	end = datetime.strptime(end_date, "%Y-%m-%d").date()
	if start > end:
		raise ValueError("start_date must be <= end_date")

	if chunk_days != 1:
		LOGGER.info(
			"chunk_days=%s requested; aggTrades still saved and processed per day.",
			chunk_days,
		)

	all_days = list(_iter_dates(start, end))
	endpoint = f"{BINANCE_FUTURES_BASE_URL}/fapi/v1/aggTrades"

	with requests.Session() as session:
		archive_only_mode = False
		with tqdm(total=len(all_days), desc="Fetching aggTrades", unit="day") as pbar:
			for day in all_days:
				out_file = save_path / f"{symbol}_aggtrades_{day.isoformat()}.csv"
				if out_file.exists():
					LOGGER.info("Skip %s (already exists).", out_file.name)
					pbar.update(1)
					continue

				day_start = datetime.combine(day, dt_time.min, tzinfo=timezone.utc)
				day_end = day_start + timedelta(days=1)
				start_ms = _to_ms(day_start)
				end_ms = _to_ms(day_end) - 1

				rows: list[dict] = []
				from_id: int | None = None
				day_failed = False
				use_archive_fallback = archive_only_mode
				day_df: pd.DataFrame | None = None

				if not use_archive_fallback:
					while True:
						params: dict[str, int | str] = {
							"symbol": symbol,
							"limit": 1000,
						}
						if from_id is None:
							params["startTime"] = start_ms
							params["endTime"] = end_ms
						else:
							params["fromId"] = from_id

						try:
							response = _request_with_retries(session, endpoint, params)
							payload = response.json()
						except RuntimeError as exc:
							if "Network policy is blocking Binance API access" in str(exc):
								LOGGER.warning(
									"%s Switching to archive-only mode from %s onward.",
									exc,
									day.isoformat(),
								)
								use_archive_fallback = True
								archive_only_mode = True
								break
							raise
						except Exception as exc:  # noqa: BLE001
							LOGGER.warning(
								"API fetch failed for %s on %s: %s. Trying archive fallback.",
								symbol,
								day.isoformat(),
								exc,
							)
							use_archive_fallback = True
							break

						if not payload:
							break

						for trade in payload:
							ts_ms = int(trade["T"])
							if ts_ms < start_ms:
								continue
							if ts_ms > end_ms:
								continue
							rows.append(
								{
									"timestamp_ms": ts_ms,
									"price": float(trade["p"]),
									"qty": float(trade["q"]),
									"is_buyer_maker": bool(trade["m"]),
									"trade_id": int(trade["a"]),
								}
							)

						last_trade = payload[-1]
						last_ts_ms = int(last_trade["T"])
						last_id = int(last_trade["a"])

						if last_ts_ms > end_ms:
							break

						from_id = last_id + 1
						time.sleep(0.5)

				pbar.update(1)

				if use_archive_fallback:
					try:
						day_df = _fetch_aggtrades_day_archive(session, symbol, day)
					except Exception as exc:  # noqa: BLE001
						LOGGER.error(
							"Archive fallback failed for %s %s: %s",
							symbol,
							day.isoformat(),
							exc,
						)
						day_failed = True
				else:
					if not rows:
						LOGGER.warning("No aggTrades returned for %s %s", symbol, day)
						continue

					day_df = pd.DataFrame(rows)
					day_df = day_df.drop_duplicates(subset=["trade_id"]).sort_values(
						["timestamp_ms", "trade_id"]
					)

				if day_failed:
					LOGGER.error("Skipping %s due to fetch failure.", day.isoformat())
					continue

				if day_df is None or day_df.empty:
					LOGGER.warning("Fetched data for %s is empty after filtering.", day)
					continue

				day_df.to_csv(out_file, index=False)
				LOGGER.info(
					"Saved %s with %s rows.",
					out_file.name,
					f"{len(day_df):,}",
				)


def fetch_klines(
	symbol: str,
	interval: str,
	start_date: str,
	end_date: str,
	save_path: str | Path,
) -> None:
	"""Fetch Binance futures klines and save a single CSV file."""
	output = Path(save_path)
	output.parent.mkdir(parents=True, exist_ok=True)

	start = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
	end = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
	end_exclusive = end + timedelta(days=1)

	start_ms = _to_ms(start)
	end_ms = _to_ms(end_exclusive)
	interval_ms = _interval_to_milliseconds(interval)

	endpoint = f"{BINANCE_FUTURES_BASE_URL}/fapi/v1/klines"
	rows: list[dict] = []
	api_failed = False

	with requests.Session() as session:
		current_ms = start_ms
		with tqdm(desc="Fetching klines", unit="batch") as pbar:
			while current_ms < end_ms:
				params = {
					"symbol": symbol,
					"interval": interval,
					"startTime": current_ms,
					"endTime": end_ms - 1,
					"limit": 1500,
				}

				try:
					response = _request_with_retries(session, endpoint, params)
					payload = response.json()
				except Exception as exc:  # noqa: BLE001
					LOGGER.warning(
						"Klines API fetch failed (%s). Switching to archive fallback.",
						exc,
					)
					api_failed = True
					rows = []
					break
				if not payload:
					break

				for candle in payload:
					rows.append(
						{
							"timestamp": pd.to_datetime(candle[0], unit="ms", utc=True),
							"open": float(candle[1]),
							"high": float(candle[2]),
							"low": float(candle[3]),
							"close": float(candle[4]),
							"volume": float(candle[5]),
							"quote_volume": float(candle[7]),
							"trade_count": int(candle[8]),
						}
					)

				last_open_ms = int(payload[-1][0])
				next_ms = last_open_ms + interval_ms
				if next_ms <= current_ms:
					next_ms = current_ms + interval_ms
				current_ms = next_ms

				pbar.update(1)
				time.sleep(0.5)

		if api_failed or not rows:
			rows = _fetch_klines_archive(
				session=session,
				symbol=symbol,
				interval=interval,
				start=start,
				end_exclusive=end_exclusive,
			)
			if rows:
				LOGGER.info("Loaded %s kline rows from archive fallback.", f"{len(rows):,}")

	if not rows:
		LOGGER.warning(
			"No klines returned for %s %s %s->%s.",
			symbol,
			interval,
			start_date,
			end_date,
		)
		return

	df = pd.DataFrame(rows)
	df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
	df.to_csv(output, index=False)
	LOGGER.info("Saved kline CSV to %s with %s rows.", output, f"{len(df):,}")


def fetch_spot_klines(
	symbol: str,
	interval: str,
	start_date: str,
	end_date: str,
	save_path: str | Path,
) -> None:
	"""Fetch Binance spot klines and save a single CSV file."""
	output = Path(save_path)
	output.parent.mkdir(parents=True, exist_ok=True)

	start = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
	end = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
	end_exclusive = end + timedelta(days=1)

	start_ms = _to_ms(start)
	end_ms = _to_ms(end_exclusive)
	interval_ms = _interval_to_milliseconds(interval)

	endpoint = f"{BINANCE_SPOT_BASE_URL}/api/v3/klines"
	rows: list[dict] = []
	api_failed = False

	with requests.Session() as session:
		current_ms = start_ms
		with tqdm(desc="Fetching spot klines", unit="batch") as pbar:
			while current_ms < end_ms:
				params = {
					"symbol": symbol,
					"interval": interval,
					"startTime": current_ms,
					"endTime": end_ms - 1,
					"limit": 1000,
				}

				try:
					response = _request_with_retries(session, endpoint, params)
					payload = response.json()
				except Exception as exc:  # noqa: BLE001
					LOGGER.warning(
						"Spot klines API fetch failed (%s). Switching to archive fallback.",
						exc,
					)
					api_failed = True
					rows = []
					break

				if not payload:
					break

				for candle in payload:
					rows.append(
						{
							"timestamp": pd.to_datetime(candle[0], unit="ms", utc=True),
							"open": float(candle[1]),
							"high": float(candle[2]),
							"low": float(candle[3]),
							"close": float(candle[4]),
							"volume": float(candle[5]),
							"quote_volume": float(candle[7]),
							"trade_count": int(candle[8]),
						}
					)

				last_open_ms = int(payload[-1][0])
				next_ms = last_open_ms + interval_ms
				if next_ms <= current_ms:
					next_ms = current_ms + interval_ms
				current_ms = next_ms

				pbar.update(1)
				time.sleep(0.5)

		if api_failed or not rows:
			rows = _fetch_spot_klines_archive(
				session=session,
				symbol=symbol,
				interval=interval,
				start=start,
				end_exclusive=end_exclusive,
			)
			if rows:
				LOGGER.info("Loaded %s spot kline rows from archive fallback.", f"{len(rows):,}")

	if not rows:
		LOGGER.warning(
			"No spot klines returned for %s %s %s->%s.",
			symbol,
			interval,
			start_date,
			end_date,
		)
		return

	df = pd.DataFrame(rows)
	df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
	df.to_csv(output, index=False)
	LOGGER.info("Saved spot kline CSV to %s with %s rows.", output, f"{len(df):,}")
