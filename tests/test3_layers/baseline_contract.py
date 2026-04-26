from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

REQUIRED_COLUMNS = [
    "timestamp",
    "signal",
    "baseline_size",
    "position",
    "pnl_bar",
    "equity",
]

NUMERIC_COLUMNS = ["baseline_size", "position", "pnl_bar", "equity"]


def _to_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


@dataclass
class BaselineContractReport:
    source_path: str
    source_type: str
    ok: bool = False
    row_count: int = 0
    missing_or_invalid_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    min_timestamp_utc: str | None = None
    max_timestamp_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_type": self.source_type,
            "ok": self.ok,
            "row_count": self.row_count,
            "missing_or_invalid_fields": list(self.missing_or_invalid_fields),
            "warnings": list(self.warnings),
            "min_timestamp_utc": self.min_timestamp_utc,
            "max_timestamp_utc": self.max_timestamp_utc,
        }


def _coerce_numeric(df: pd.DataFrame, col: str, report: BaselineContractReport) -> pd.Series:
    out = pd.to_numeric(df[col], errors="coerce")
    bad_non_numeric = int(out.isna().sum())
    if bad_non_numeric > 0:
        report.missing_or_invalid_fields.append(
            f"{col}: contains {bad_non_numeric} non-numeric values"
        )

    if bad_non_numeric == 0:
        finite_mask = np.isfinite(out.to_numpy(dtype=np.float64))
        n_non_finite = int((~finite_mask).sum())
        if n_non_finite > 0:
            report.missing_or_invalid_fields.append(
                f"{col}: contains {n_non_finite} non-finite values"
            )

    return out.astype(np.float64)


def validate_external_baseline_csv(path: Path) -> tuple[pd.DataFrame | None, BaselineContractReport]:
    report = BaselineContractReport(
        source_path=_to_display_path(path),
        source_type="external",
    )

    if not path.exists():
        report.missing_or_invalid_fields.append(
            "file: missing external baseline CSV"
        )
        return None, report

    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        report.missing_or_invalid_fields.append(f"file: unable to read CSV ({exc})")
        return None, report

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        report.missing_or_invalid_fields.append(
            f"columns: missing required columns {missing_cols}"
        )
        return None, report

    df = raw[REQUIRED_COLUMNS].copy()
    report.row_count = int(len(df))
    if report.row_count == 0:
        report.missing_or_invalid_fields.append("rows: external baseline CSV is empty")
        return None, report

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    n_bad_ts = int(ts.isna().sum())
    if n_bad_ts > 0:
        report.missing_or_invalid_fields.append(
            f"timestamp: contains {n_bad_ts} invalid UTC values"
        )
    else:
        if not bool(ts.is_monotonic_increasing):
            report.missing_or_invalid_fields.append(
                "timestamp: must be strictly sorted ascending"
            )

        dup_count = int(pd.Series(ts).duplicated().sum())
        if dup_count > 0:
            report.missing_or_invalid_fields.append(
                f"timestamp: contains {dup_count} duplicate rows"
            )

        diff = pd.Series(ts).diff().dropna()
        non_pos = int((diff <= pd.Timedelta(0)).sum())
        if non_pos > 0:
            report.missing_or_invalid_fields.append(
                f"timestamp: has {non_pos} non-increasing steps"
            )

        if len(diff) > 0:
            delta_min = diff.dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
            med = float(np.median(delta_min))
            if not np.isclose(med, 15.0, atol=1e-6):
                report.warnings.append(
                    f"timestamp interval median is {med:.6f}m (expected 15m)"
                )

    df["timestamp"] = ts

    for col in NUMERIC_COLUMNS:
        df[col] = _coerce_numeric(df, col, report)

    if "baseline_size" in df.columns:
        n_neg = int((df["baseline_size"] < 0).sum())
        if n_neg > 0:
            report.missing_or_invalid_fields.append(
                f"baseline_size: contains {n_neg} values below 0"
            )

    # Ensure there are no NaN values in required numeric fields after coercion.
    for col in NUMERIC_COLUMNS:
        n_nan = int(df[col].isna().sum())
        if n_nan > 0:
            report.missing_or_invalid_fields.append(
                f"{col}: contains {n_nan} NaN values after coercion"
            )

    if report.missing_or_invalid_fields:
        return None, report

    report.ok = True
    report.min_timestamp_utc = df["timestamp"].min().isoformat()
    report.max_timestamp_utc = df["timestamp"].max().isoformat()
    return df, report
