from __future__ import annotations

import argparse
import io
import logging
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.exceptions import HTTPError


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.binance_fetch import (  # noqa: E402
    BINANCE_ARCHIVE_BASE_URL,
    BINANCE_FUTURES_BASE_URL,
    _request_with_retries,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_START_DATE = "2021-01-01"
DEFAULT_END_DATE = "2026-04-13"
DEFAULT_OI_PERIOD = "15m"
DEFAULT_FUNDING_DIR = PROJECT_ROOT / "data" / "raw" / "funding"
DEFAULT_OI_DIR = PROJECT_ROOT / "data" / "raw" / "open_interest"


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _to_ms(ts: datetime) -> int:
    return int(ts.timestamp() * 1000)


def _parse_date_utc(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _iter_days(start_day: date, end_day: date):
    current = start_day
    while current <= end_day:
        yield current
        current += timedelta(days=1)


def _iter_month_starts(start_day: date, end_day: date):
    current = date(start_day.year, start_day.month, 1)
    last = date(end_day.year, end_day.month, 1)
    while current <= last:
        yield current
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {c.lower(): c for c in columns}
    for name in candidates:
        found = normalized.get(name.lower())
        if found is not None:
            return found
    return None


def _read_first_csv_from_zip(zip_bytes: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError("Archive zip does not contain a CSV entry")
        csv_bytes = zf.read(names[0])
    return pd.read_csv(io.BytesIO(csv_bytes))


def _parse_timestamp_to_utc(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric_ratio = float(numeric.notna().mean()) if len(series) else 0.0
    if numeric_ratio > 0.80:
        return pd.to_datetime(numeric, unit="ms", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def _timestamp_to_epoch_ms(ts: pd.Series) -> pd.Series:
    """Convert timezone-aware datetime series to epoch milliseconds robustly.

    Pandas may store tz-aware datetimes in ms, us, or ns resolution depending on
    parse path. This normalizes each to epoch milliseconds for range filtering.
    """
    raw = ts.astype("int64")
    if len(raw) == 0:
        return raw

    max_abs = int(raw.abs().max())
    if max_abs >= 10**17:
        # datetime64[ns]
        return raw // 1_000_000
    if max_abs >= 10**14:
        # datetime64[us]
        return raw // 1_000
    # datetime64[ms]
    return raw


def fetch_funding_history(
    session: requests.Session,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    endpoint = f"{BINANCE_FUTURES_BASE_URL}/fapi/v1/fundingRate"
    rows: list[dict] = []
    cursor = start_ms

    while cursor <= end_ms:
        params = {
            "symbol": symbol,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1000,
        }
        response = _request_with_retries(session=session, url=endpoint, params=params)
        payload = response.json()

        if not payload:
            break

        max_ts = cursor
        for item in payload:
            ts_ms = int(item["fundingTime"])
            max_ts = max(max_ts, ts_ms)
            rows.append(
                {
                    "timestamp": pd.to_datetime(ts_ms, unit="ms", utc=True),
                    "funding_rate": float(item["fundingRate"]),
                }
            )

        next_cursor = max_ts + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor

        if len(payload) < 1000:
            break
        time.sleep(0.2)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    return df.reset_index(drop=True)


def fetch_open_interest_history(
    session: requests.Session,
    pair: str,
    period: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    endpoint = f"{BINANCE_FUTURES_BASE_URL}/futures/data/openInterestHist"
    rows: list[dict] = []
    cursor = start_ms

    while cursor <= end_ms:
        params = {
            "pair": pair,
            "contractType": "PERPETUAL",
            "period": period,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 500,
        }
        response = _request_with_retries(session=session, url=endpoint, params=params)
        payload = response.json()

        if not payload:
            break

        max_ts = cursor
        for item in payload:
            ts_ms = int(item["timestamp"])
            max_ts = max(max_ts, ts_ms)

            if "sumOpenInterest" in item:
                oi_raw = item["sumOpenInterest"]
            elif "openInterest" in item:
                oi_raw = item["openInterest"]
            else:
                continue

            rows.append(
                {
                    "timestamp": pd.to_datetime(ts_ms, unit="ms", utc=True),
                    "open_interest": float(oi_raw),
                }
            )

        next_cursor = max_ts + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor

        if len(payload) < 500:
            break
        time.sleep(0.2)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open_interest"])

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    return df.reset_index(drop=True)


def fetch_funding_history_archive(
    session: requests.Session,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    start_day = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).date()
    end_day = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).date()

    frames: list[pd.DataFrame] = []
    months_loaded = 0
    for month_start in _iter_month_starts(start_day, end_day):
        ym = month_start.strftime("%Y-%m")
        archive_url = (
            f"{BINANCE_ARCHIVE_BASE_URL}/data/futures/um/monthly/fundingRate/"
            f"{symbol}/{symbol}-fundingRate-{ym}.zip"
        )
        try:
            response = _request_with_retries(
                session=session,
                url=archive_url,
                params={},
                max_retries=3,
                timeout_seconds=60,
            )
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 404:
                LOGGER.info("Funding monthly archive not found for %s. Stopping monthly archive fetch.", ym)
                break
            raise

        raw_df = _read_first_csv_from_zip(response.content)
        if raw_df.empty:
            continue

        ts_col = _pick_column(
            list(raw_df.columns),
            ["calc_time", "fundingTime", "funding_time", "timestamp"],
        )
        rate_col = _pick_column(
            list(raw_df.columns),
            ["last_funding_rate", "funding_rate", "fundingRate", "funding"],
        )
        if ts_col is None or rate_col is None:
            LOGGER.warning(
                "Skipping malformed funding archive for %s (ts_col=%s, rate_col=%s).",
                ym,
                ts_col,
                rate_col,
            )
            continue

        chunk = pd.DataFrame(
            {
                "timestamp": _parse_timestamp_to_utc(raw_df[ts_col]),
                "funding_rate": pd.to_numeric(raw_df[rate_col], errors="coerce"),
            }
        )
        chunk = chunk.dropna(subset=["timestamp", "funding_rate"]).copy()
        finite_mask = np.isfinite(chunk["funding_rate"].to_numpy(dtype=np.float64))
        chunk = chunk.loc[finite_mask].copy()
        if len(chunk) == 0:
            continue

        frames.append(chunk[["timestamp", "funding_rate"]])
        months_loaded += 1

    if not frames:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    ts_ms = _timestamp_to_epoch_ms(df["timestamp"])
    df = df[(ts_ms >= start_ms) & (ts_ms <= end_ms)].reset_index(drop=True)

    LOGGER.info("Funding archive fetch loaded %s month files, %s rows.", months_loaded, len(df))
    return df


def fetch_open_interest_metrics_archive(
    session: requests.Session,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    start_day = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).date()
    end_day = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).date()

    frames: list[pd.DataFrame] = []
    missing_days = 0
    loaded_days = 0

    for day in _iter_days(start_day, end_day):
        day_str = day.isoformat()
        archive_url = (
            f"{BINANCE_ARCHIVE_BASE_URL}/data/futures/um/daily/metrics/"
            f"{symbol}/{symbol}-metrics-{day_str}.zip"
        )
        try:
            response = _request_with_retries(
                session=session,
                url=archive_url,
                params={},
                max_retries=3,
                timeout_seconds=60,
            )
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 404:
                missing_days += 1
                continue
            raise

        raw_df = _read_first_csv_from_zip(response.content)
        if raw_df.empty:
            continue

        ts_col = _pick_column(
            list(raw_df.columns),
            ["create_time", "timestamp", "time", "ts"],
        )
        oi_col = _pick_column(
            list(raw_df.columns),
            ["sum_open_interest", "sumOpenInterest", "open_interest", "openInterest"],
        )
        if ts_col is None or oi_col is None:
            LOGGER.warning(
                "Skipping malformed metrics archive for %s (ts_col=%s, oi_col=%s).",
                day_str,
                ts_col,
                oi_col,
            )
            continue

        chunk = pd.DataFrame(
            {
                "timestamp": _parse_timestamp_to_utc(raw_df[ts_col]),
                "open_interest": pd.to_numeric(raw_df[oi_col], errors="coerce"),
            }
        )
        chunk = chunk.dropna(subset=["timestamp", "open_interest"]).copy()
        finite_mask = np.isfinite(chunk["open_interest"].to_numpy(dtype=np.float64))
        chunk = chunk.loc[finite_mask].copy()
        if len(chunk) == 0:
            continue

        frames.append(chunk[["timestamp", "open_interest"]])
        loaded_days += 1

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open_interest"])

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    ts_ms = _timestamp_to_epoch_ms(df["timestamp"])
    df = df[(ts_ms >= start_ms) & (ts_ms <= end_ms)].reset_index(drop=True)

    LOGGER.info(
        "Open interest metrics archive loaded %s day files, missing %s days, %s rows.",
        loaded_days,
        missing_days,
        len(df),
    )
    return df


def run_fetch_layer1_inputs(
    symbol: str = DEFAULT_SYMBOL,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    oi_period: str = DEFAULT_OI_PERIOD,
    funding_dir: Path = DEFAULT_FUNDING_DIR,
    open_interest_dir: Path = DEFAULT_OI_DIR,
) -> dict:
    _setup_logging()

    start_ts = _parse_date_utc(start_date)
    end_ts = _parse_date_utc(end_date) + timedelta(days=1) - timedelta(milliseconds=1)
    if start_ts > end_ts:
        raise ValueError("start_date must be <= end_date")

    start_ms = _to_ms(start_ts)
    end_ms = _to_ms(end_ts)

    funding_dir.mkdir(parents=True, exist_ok=True)
    open_interest_dir.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        LOGGER.info("Fetching funding history from archive: %s %s -> %s", symbol, start_date, end_date)
        funding_df = fetch_funding_history_archive(
            session=session,
            symbol=symbol,
            start_ms=start_ms,
            end_ms=end_ms,
        )

        if funding_df.empty:
            LOGGER.warning("Funding archive returned no rows. Falling back to funding API.")
            funding_df = fetch_funding_history(
                session=session,
                symbol=symbol,
                start_ms=start_ms,
                end_ms=end_ms,
            )
        else:
            max_funding_ms = int(funding_df["timestamp"].max().timestamp() * 1000)
            if max_funding_ms < end_ms:
                LOGGER.info(
                    "Funding archive does not cover full range (max=%s). Attempting API tail fill.",
                    funding_df["timestamp"].max().isoformat(),
                )
                try:
                    tail_df = fetch_funding_history(
                        session=session,
                        symbol=symbol,
                        start_ms=max_funding_ms + 1,
                        end_ms=end_ms,
                    )
                    if not tail_df.empty:
                        funding_df = pd.concat([funding_df, tail_df], ignore_index=True)
                        funding_df = (
                            funding_df.drop_duplicates(subset=["timestamp"], keep="last")
                            .sort_values("timestamp")
                            .reset_index(drop=True)
                        )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Funding API tail fill failed. Keeping archive data only: %s", exc)

        LOGGER.info("Fetching open interest from metrics archive: %s %s -> %s", symbol, start_date, end_date)
        oi_df = fetch_open_interest_metrics_archive(
            session=session,
            symbol=symbol,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        if oi_df.empty:
            LOGGER.warning("Open interest archive returned no rows. Falling back to OI API.")
            oi_df = fetch_open_interest_history(
                session=session,
                pair=symbol,
                period=oi_period,
                start_ms=start_ms,
                end_ms=end_ms,
            )

    funding_out = funding_dir / f"{symbol}_funding_{start_date}_{end_date}.csv"
    oi_out = open_interest_dir / f"{symbol}_open_interest_{oi_period}_{start_date}_{end_date}.csv"

    funding_df.to_csv(funding_out, index=False)
    oi_df.to_csv(oi_out, index=False)

    summary = {
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "oi_period": oi_period,
        "funding_path": str(funding_out),
        "funding_rows": int(len(funding_df)),
        "funding_min_timestamp": funding_df["timestamp"].min().isoformat() if len(funding_df) else None,
        "funding_max_timestamp": funding_df["timestamp"].max().isoformat() if len(funding_df) else None,
        "open_interest_path": str(oi_out),
        "open_interest_rows": int(len(oi_df)),
        "open_interest_min_timestamp": oi_df["timestamp"].min().isoformat() if len(oi_df) else None,
        "open_interest_max_timestamp": oi_df["timestamp"].max().isoformat() if len(oi_df) else None,
    }
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch funding and open interest inputs for Test 3 Layer 1")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--oi-period", default=DEFAULT_OI_PERIOD)
    parser.add_argument("--funding-dir", default=str(DEFAULT_FUNDING_DIR))
    parser.add_argument("--open-interest-dir", default=str(DEFAULT_OI_DIR))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = run_fetch_layer1_inputs(
        symbol=args.symbol,
        start_date=args.start_date,
        end_date=args.end_date,
        oi_period=args.oi_period,
        funding_dir=Path(args.funding_dir),
        open_interest_dir=Path(args.open_interest_dir),
    )

    print("=== FETCH LAYER1 INPUTS ===")
    print(f"Funding rows:       {result['funding_rows']}")
    print(f"Funding min/max:    {result['funding_min_timestamp']} -> {result['funding_max_timestamp']}")
    print(f"Funding file:       {result['funding_path']}")
    print(f"Open Interest rows: {result['open_interest_rows']}")
    print(
        "Open Interest min/max: "
        f"{result['open_interest_min_timestamp']} -> {result['open_interest_max_timestamp']}"
    )
    print(f"Open Interest file: {result['open_interest_path']}")
    print("===========================")


if __name__ == "__main__":
    main()
