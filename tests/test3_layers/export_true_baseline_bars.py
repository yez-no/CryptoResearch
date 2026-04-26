from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "configs" / "baseline_lock" / "baseline_bars_true.csv"
DEFAULT_OUTPUT_META = PROJECT_ROOT / "configs" / "baseline_lock" / "baseline_bars_true.meta.json"


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _to_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_utc_timestamp(series: pd.Series, col_name: str) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    invalid = int(ts.isna().sum())
    if invalid > 0:
        raise ValueError(f"Column '{col_name}' has {invalid} invalid UTC timestamps")
    return ts


def _coerce_finite_numeric(
    series: pd.Series,
    col_name: str,
    min_value: float | None = None,
) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    bad_numeric = int(out.isna().sum())
    if bad_numeric > 0:
        raise ValueError(f"Column '{col_name}' has {bad_numeric} non-numeric values")

    finite_mask = np.isfinite(out.to_numpy(dtype=np.float64))
    if not bool(np.all(finite_mask)):
        n_non_finite = int((~finite_mask).sum())
        raise ValueError(f"Column '{col_name}' has {n_non_finite} non-finite values")

    out = out.astype(np.float64)
    if min_value is not None:
        bad_min = int((out < float(min_value)).sum())
        if bad_min > 0:
            raise ValueError(
                f"Column '{col_name}' has {bad_min} values below minimum {min_value}"
            )

    return out


def _normalize_signal(series: pd.Series, col_name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")

    # Numeric path: accept finite numeric and collapse to -1/0/+1 sign signal.
    if float(numeric.notna().mean()) >= 0.95:
        if numeric.isna().any():
            bad = int(numeric.isna().sum())
            raise ValueError(f"Column '{col_name}' has {bad} invalid numeric signal rows")
        sig = np.sign(numeric.to_numpy(dtype=np.float64)).astype(np.int8)
        return pd.Series(sig, index=series.index, dtype=np.int8)

    raw = series.astype(str).str.strip().str.upper()
    out = pd.Series(np.nan, index=series.index, dtype=np.float64)

    long_values = {"LONG", "BUY", "BULL", "L", "+1", "1"}
    short_values = {"SHORT", "SELL", "BEAR", "S", "-1"}
    flat_values = {"FLAT", "NEUTRAL", "NONE", "HOLD", "0", ""}

    out[raw.isin(long_values)] = 1.0
    out[raw.isin(short_values)] = -1.0
    out[raw.isin(flat_values)] = 0.0

    unresolved = out.isna()
    if bool(unresolved.any()):
        uniq = sorted(raw[unresolved].dropna().unique().tolist())
        sample = uniq[:20]
        raise ValueError(
            f"Column '{col_name}' has unmapped signal labels. "
            f"Sample unresolved values: {sample}"
        )

    return out.astype(np.int8)


def export_true_baseline_bars(
    input_csv: Path,
    output_csv: Path,
    output_meta: Path,
    timestamp_col: str,
    signal_col: str,
    size_col: str,
    position_col: str,
    pnl_col: str,
    equity_col: str,
) -> dict[str, object]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    raw = pd.read_csv(input_csv)
    required_src = [
        timestamp_col,
        signal_col,
        size_col,
        position_col,
        pnl_col,
        equity_col,
    ]
    missing = [c for c in required_src if c not in raw.columns]
    if missing:
        raise ValueError(f"Input CSV missing mapped columns: {missing}")

    out = pd.DataFrame()
    out["timestamp"] = _coerce_utc_timestamp(raw[timestamp_col], timestamp_col)
    out["signal"] = _normalize_signal(raw[signal_col], signal_col)
    out["baseline_size"] = _coerce_finite_numeric(raw[size_col], size_col, min_value=0.0)
    out["position"] = _coerce_finite_numeric(raw[position_col], position_col)
    out["pnl_bar"] = _coerce_finite_numeric(raw[pnl_col], pnl_col)
    out["equity"] = _coerce_finite_numeric(raw[equity_col], equity_col)

    out = out.sort_values("timestamp").reset_index(drop=True)

    dup_count = int(out.duplicated(subset=["timestamp"]).sum())
    if dup_count > 0:
        raise ValueError(f"Detected {dup_count} duplicate timestamps after normalization")

    if len(out) == 0:
        raise ValueError("Export result has zero rows")

    null_count = int(out.isna().sum().sum())
    if null_count > 0:
        raise ValueError(f"Export result still contains {null_count} null values")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(output_csv, index=False)

    input_sha = _sha256_file(input_csv)
    output_sha = _sha256_file(output_csv)

    meta = {
        "exported_at_utc": _utc_now_iso(),
        "source_input_csv": _to_display_path(input_csv),
        "source_input_sha256": input_sha,
        "output_csv": _to_display_path(output_csv),
        "output_csv_sha256": output_sha,
        "rows": int(len(out)),
        "timestamp_min_utc": out["timestamp"].min().isoformat(),
        "timestamp_max_utc": out["timestamp"].max().isoformat(),
        "column_mapping": {
            "timestamp": timestamp_col,
            "signal": signal_col,
            "baseline_size": size_col,
            "position": position_col,
            "pnl_bar": pnl_col,
            "equity": equity_col,
        },
        "contract_checks": {
            "timestamp_utc": True,
            "timestamp_sorted": bool(out["timestamp"].is_monotonic_increasing),
            "duplicate_timestamp_count": dup_count,
            "all_columns_non_null": null_count == 0,
            "baseline_size_non_negative": bool((out["baseline_size"] >= 0.0).all()),
            "signal_unique_values": sorted(out["signal"].astype(int).unique().tolist()),
        },
    }

    with output_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "status": "EXPORT_OK",
        "rows": int(len(out)),
        "output_csv": _to_display_path(output_csv),
        "output_meta": _to_display_path(output_meta),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export true HMM+OFI baseline bars into Layer 1 eval contract format"
    )
    parser.add_argument("--input-csv", required=True, help="Source engine bar-level CSV")
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--output-meta", default=str(DEFAULT_OUTPUT_META))

    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument("--signal-col", default="signal")
    parser.add_argument("--size-col", default="baseline_size")
    parser.add_argument("--position-col", default="position")
    parser.add_argument("--pnl-col", default="pnl_bar")
    parser.add_argument("--equity-col", default="equity")
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    input_csv = _resolve_path(args.input_csv)
    output_csv = _resolve_path(args.output_csv)
    output_meta = _resolve_path(args.output_meta)

    try:
        result = export_true_baseline_bars(
            input_csv=input_csv,
            output_csv=output_csv,
            output_meta=output_meta,
            timestamp_col=args.timestamp_col,
            signal_col=args.signal_col,
            size_col=args.size_col,
            position_col=args.position_col,
            pnl_col=args.pnl_col,
            equity_col=args.equity_col,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}")
        raise SystemExit(1) from exc

    print("=== EXPORT TRUE BASELINE BARS ===")
    print(f"Status:     {result['status']}")
    print(f"Rows:       {result['rows']}")
    print(f"Output CSV: {result['output_csv']}")
    print(f"Meta JSON:  {result['output_meta']}")
    print("=================================")


if __name__ == "__main__":
    main()
