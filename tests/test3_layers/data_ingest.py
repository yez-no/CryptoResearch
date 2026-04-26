from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

FUNDING_DIR = PROJECT_ROOT / "data" / "raw" / "funding"
OPEN_INTEREST_DIR = PROJECT_ROOT / "data" / "raw" / "open_interest"
SPOT_KLINES_DIR = PROJECT_ROOT / "data" / "raw" / "spot_klines"


@dataclass
class ValidationReport:
    source_type: str
    source_path: str
    ok: bool
    rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    min_timestamp: str | None = None
    max_timestamp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "ok": self.ok,
            "rows": self.rows,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
        }


def ensure_ingest_directories() -> dict[str, Path]:
    FUNDING_DIR.mkdir(parents=True, exist_ok=True)
    OPEN_INTEREST_DIR.mkdir(parents=True, exist_ok=True)
    SPOT_KLINES_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "funding_dir": FUNDING_DIR,
        "open_interest_dir": OPEN_INTEREST_DIR,
        "spot_klines_dir": SPOT_KLINES_DIR,
    }


def find_latest_csv(directory: Path) -> Path | None:
    if not directory.exists():
        return None
    candidates = sorted(directory.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return None
    return candidates[-1]


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {c.lower(): c for c in columns}
    for name in candidates:
        found = normalized.get(name.lower())
        if found is not None:
            return found
    return None


def _coerce_timestamp_utc(series: pd.Series, col_name: str) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    if ts.isna().all():
        raise ValueError(f"Unable to parse UTC timestamps from column '{col_name}'")
    return ts


def _validate_ts_order(df: pd.DataFrame, ts_col: str, warnings: list[str]) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=[ts_col]).copy()
    dropped_nan = before - len(df)
    if dropped_nan > 0:
        warnings.append(f"Dropped {dropped_nan} rows with invalid timestamps.")

    df = df.sort_values(ts_col).reset_index(drop=True)
    dup = int(df.duplicated(subset=[ts_col]).sum())
    if dup > 0:
        warnings.append(f"Dropped {dup} duplicate timestamp rows (kept last).")
        df = df.drop_duplicates(subset=[ts_col], keep="last").reset_index(drop=True)
    return df


def _finalize_numeric_column(
    df: pd.DataFrame,
    source_col: str,
    out_col: str,
    warnings: list[str],
) -> pd.DataFrame:
    numeric = pd.to_numeric(df[source_col], errors="coerce")
    invalid = int(numeric.isna().sum())
    if invalid > 0:
        warnings.append(f"Dropped {invalid} rows with non-numeric values in '{source_col}'.")
    df[out_col] = numeric
    df = df.dropna(subset=[out_col]).copy()

    finite_mask = np.isfinite(df[out_col].to_numpy(dtype=np.float64))
    non_finite = int((~finite_mask).sum())
    if non_finite > 0:
        warnings.append(f"Dropped {non_finite} rows with non-finite '{source_col}' values.")
        df = df.loc[finite_mask].copy()
    return df


def load_funding_csv(path: Path) -> tuple[pd.DataFrame, ValidationReport]:
    report = ValidationReport(
        source_type="funding",
        source_path=str(path),
        ok=False,
        rows=0,
    )

    if not path.exists():
        report.errors.append(f"Funding file not found: {path}")
        return pd.DataFrame(), report

    raw = pd.read_csv(path)
    if raw.empty:
        report.errors.append("Funding file is empty.")
        return pd.DataFrame(), report

    ts_col = _pick_column(list(raw.columns), ["timestamp", "fundingTime", "funding_time"])
    rate_col = _pick_column(list(raw.columns), ["funding_rate", "fundingRate", "funding"])

    if ts_col is None:
        report.errors.append("Funding schema missing timestamp column.")
    if rate_col is None:
        report.errors.append("Funding schema missing funding_rate column.")
    if report.errors:
        return pd.DataFrame(), report

    df = raw.copy()
    df["timestamp"] = _coerce_timestamp_utc(df[ts_col], ts_col)
    df = _validate_ts_order(df, "timestamp", report.warnings)
    df = _finalize_numeric_column(df, rate_col, "funding_rate", report.warnings)

    out = df[["timestamp", "funding_rate"]].copy()
    report.rows = int(len(out))
    if report.rows == 0:
        report.errors.append("No valid funding rows after validation.")
        return pd.DataFrame(), report

    report.min_timestamp = out["timestamp"].min().isoformat()
    report.max_timestamp = out["timestamp"].max().isoformat()
    report.ok = True
    return out.reset_index(drop=True), report


def load_open_interest_csv(path: Path) -> tuple[pd.DataFrame, ValidationReport]:
    report = ValidationReport(
        source_type="open_interest",
        source_path=str(path),
        ok=False,
        rows=0,
    )

    if not path.exists():
        report.errors.append(f"Open interest file not found: {path}")
        return pd.DataFrame(), report

    raw = pd.read_csv(path)
    if raw.empty:
        report.errors.append("Open interest file is empty.")
        return pd.DataFrame(), report

    ts_col = _pick_column(list(raw.columns), ["timestamp", "time", "ts"])
    oi_col = _pick_column(
        list(raw.columns),
        [
            "open_interest",
            "openInterest",
            "sumOpenInterest",
            "open_interest_value",
            "sumOpenInterestValue",
        ],
    )

    if ts_col is None:
        report.errors.append("Open interest schema missing timestamp column.")
    if oi_col is None:
        report.errors.append("Open interest schema missing open interest column.")
    if report.errors:
        return pd.DataFrame(), report

    df = raw.copy()
    df["timestamp"] = _coerce_timestamp_utc(df[ts_col], ts_col)
    df = _validate_ts_order(df, "timestamp", report.warnings)
    df = _finalize_numeric_column(df, oi_col, "open_interest", report.warnings)

    out = df[["timestamp", "open_interest"]].copy()
    report.rows = int(len(out))
    if report.rows == 0:
        report.errors.append("No valid open interest rows after validation.")
        return pd.DataFrame(), report

    report.min_timestamp = out["timestamp"].min().isoformat()
    report.max_timestamp = out["timestamp"].max().isoformat()
    report.ok = True
    return out.reset_index(drop=True), report


def load_latest_funding_csv() -> tuple[pd.DataFrame, ValidationReport, Path | None]:
    latest = find_latest_csv(FUNDING_DIR)
    if latest is None:
        report = ValidationReport(
            source_type="funding",
            source_path=str(FUNDING_DIR),
            ok=False,
            rows=0,
            errors=["No funding CSV found in data/raw/funding/"],
        )
        return pd.DataFrame(), report, None
    df, report = load_funding_csv(latest)
    return df, report, latest


def load_latest_open_interest_csv() -> tuple[pd.DataFrame, ValidationReport, Path | None]:
    latest = find_latest_csv(OPEN_INTEREST_DIR)
    if latest is None:
        report = ValidationReport(
            source_type="open_interest",
            source_path=str(OPEN_INTEREST_DIR),
            ok=False,
            rows=0,
            errors=["No open interest CSV found in data/raw/open_interest/"],
        )
        return pd.DataFrame(), report, None
    df, report = load_open_interest_csv(latest)
    return df, report, latest


def load_spot_klines_csv(path: Path) -> tuple[pd.DataFrame, ValidationReport]:
    report = ValidationReport(
        source_type="spot_klines",
        source_path=str(path),
        ok=False,
        rows=0,
    )

    if not path.exists():
        report.errors.append(f"Spot klines file not found: {path}")
        return pd.DataFrame(), report

    raw = pd.read_csv(path)
    if raw.empty:
        report.errors.append("Spot klines file is empty.")
        return pd.DataFrame(), report

    ts_col = _pick_column(list(raw.columns), ["timestamp", "open_time", "openTime", "time", "ts"])
    open_col = _pick_column(list(raw.columns), ["open"])
    high_col = _pick_column(list(raw.columns), ["high"])
    low_col = _pick_column(list(raw.columns), ["low"])
    close_col = _pick_column(list(raw.columns), ["close"])
    volume_col = _pick_column(list(raw.columns), ["volume"])

    if ts_col is None:
        report.errors.append("Spot klines schema missing timestamp column.")
    if open_col is None:
        report.errors.append("Spot klines schema missing open column.")
    if high_col is None:
        report.errors.append("Spot klines schema missing high column.")
    if low_col is None:
        report.errors.append("Spot klines schema missing low column.")
    if close_col is None:
        report.errors.append("Spot klines schema missing close column.")
    if volume_col is None:
        report.errors.append("Spot klines schema missing volume column.")
    if report.errors:
        return pd.DataFrame(), report

    df = raw.copy()
    df["timestamp"] = _coerce_timestamp_utc(df[ts_col], ts_col)
    df = _validate_ts_order(df, "timestamp", report.warnings)

    df = _finalize_numeric_column(df, open_col, "open", report.warnings)
    df = _finalize_numeric_column(df, high_col, "high", report.warnings)
    df = _finalize_numeric_column(df, low_col, "low", report.warnings)
    df = _finalize_numeric_column(df, close_col, "close", report.warnings)
    df = _finalize_numeric_column(df, volume_col, "volume", report.warnings)

    out = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    report.rows = int(len(out))
    if report.rows == 0:
        report.errors.append("No valid spot klines rows after validation.")
        return pd.DataFrame(), report

    report.min_timestamp = out["timestamp"].min().isoformat()
    report.max_timestamp = out["timestamp"].max().isoformat()
    report.ok = True
    return out.reset_index(drop=True), report


def load_latest_spot_klines_csv() -> tuple[pd.DataFrame, ValidationReport, Path | None]:
    latest = find_latest_csv(SPOT_KLINES_DIR)
    if latest is None:
        report = ValidationReport(
            source_type="spot_klines",
            source_path=str(SPOT_KLINES_DIR),
            ok=False,
            rows=0,
            errors=["No spot klines CSV found in data/raw/spot_klines/"],
        )
        return pd.DataFrame(), report, None

    df, report = load_spot_klines_csv(latest)
    return df, report, latest
