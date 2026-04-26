"""Build OFI 15m historical series from downloaded daily aggTrades ZIP files."""

from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"

ZIP_DIR = PROJECT_ROOT / "data" / "raw" / "aggtrades_daily"
OUT_FILE_2021_2024 = EXECUTION_ROOT / "data" / "ofi_15min_2021-01-01_2024-12-31.csv"
EXISTING_OFI_2025_2026 = PROJECT_ROOT / "data" / "raw" / "ofi_15min_2025-10-01_2026-04-13.csv"
OUT_FILE_FULL = EXECUTION_ROOT / "data" / "ofi_15min_2021-01-01_2026-04-13.csv"


def _infer_timestamp_unit(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return "ms"
    max_abs = float(vals.abs().max())
    if max_abs >= 1e14:
        return "us"
    return "ms"


def _parse_is_buyer_maker(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip().str.lower()
    mapped = raw.map(
        {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        }
    )
    return mapped


def parse_zip(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            logger.warning("No CSV inside %s, skipping.", zip_path.name)
            return pd.DataFrame()

        csv_name = csv_names[0]
        with zf.open(csv_name) as f:
            # Archive files may contain one header row; skip it to avoid parser failures.
            df = pd.read_csv(
                f,
                skiprows=1,
                header=None,
                engine="python",
                names=[
                    "agg_trade_id",
                    "price",
                    "quantity",
                    "first_trade_id",
                    "last_trade_id",
                    "transact_time",
                    "is_buyer_maker",
                ],
            )

    if df.empty:
        return df

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["transact_time"] = pd.to_numeric(df["transact_time"], errors="coerce")
    df["is_buyer_maker"] = _parse_is_buyer_maker(df["is_buyer_maker"])

    ts_unit = _infer_timestamp_unit(df["transact_time"])
    df["ts"] = pd.to_datetime(df["transact_time"], unit=ts_unit, utc=True, errors="coerce")

    df = df.dropna(subset=["quantity", "is_buyer_maker", "ts"]).copy()
    if df.empty:
        return df

    # Cont et al. style sign convention in this project: buy taker (+1), sell taker (-1).
    df["side"] = np.where(df["is_buyer_maker"], -1.0, 1.0)
    return df


def _save_series(series: pd.Series, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df = series.reset_index()
    out_df.columns = ["timestamp", "ofi"]
    out_df.to_csv(out_file, index=False)
    logger.info("Saved OFI CSV %s (%s rows)", out_file, len(out_df))


def _load_ofi_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"OFI source file not found: {path}")
    df = pd.read_csv(path)
    if "timestamp" not in df.columns or "ofi" not in df.columns:
        raise ValueError(f"OFI file must contain timestamp and ofi columns: {path}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["ofi"] = pd.to_numeric(df["ofi"], errors="coerce")
    df = df.dropna(subset=["timestamp", "ofi"])
    return df


def build_ofi_from_available_zips() -> tuple[pd.Series, list[str]]:
    all_ofi: list[pd.Series] = []
    failed_days: list[str] = []
    processed = 0

    for zip_file in sorted(ZIP_DIR.glob("*.zip")):
        zip_date = zip_file.stem.replace("BTCUSDT-aggTrades-", "")

        try:
            df = parse_zip(zip_file)
            if df.empty:
                failed_days.append(zip_date)
                logger.warning("Empty/invalid data after parsing %s; skipped.", zip_file.name)
                continue

            df = df.set_index("ts", drop=True)
            df["ofi_comp"] = df["side"] * df["quantity"]

            # Required: use 15min (not 15T).
            ofi_15 = df["ofi_comp"].resample("15min").sum().dropna()
            if ofi_15.empty:
                failed_days.append(zip_date)
                logger.warning("No 15m OFI output for %s; skipped.", zip_file.name)
                continue

            ofi_15.name = "ofi"
            all_ofi.append(ofi_15)
            processed += 1

            # Remove ZIP only after successful parse + OFI computation to save disk.
            os.remove(zip_file)
        except Exception as exc:  # noqa: BLE001
            failed_days.append(zip_date)
            logger.warning("Error processing %s: %s", zip_file.name, exc)

    if not all_ofi:
        raise RuntimeError("No OFI data generated from available ZIP archives.")

    full_series = pd.concat(all_ofi)
    full_series = full_series.groupby(full_series.index).mean().sort_index()

    logger.info("Processed ZIP days successfully: %s", processed)
    logger.info("Failed/Skipped days: %s", len(failed_days))
    return full_series, failed_days


def merge_full_horizon(ofi_2021_2024_path: Path, ofi_2025_2026_path: Path, out_path: Path) -> None:
    older = _load_ofi_file(ofi_2021_2024_path)
    newer = _load_ofi_file(ofi_2025_2026_path)

    merged = pd.concat([older, newer], ignore_index=True)
    merged = merged.drop_duplicates(subset=["timestamp"], keep="last")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    logger.info("Saved full-horizon OFI CSV %s (%s rows)", out_path, len(merged))


def main() -> None:
    if not ZIP_DIR.exists():
        raise FileNotFoundError(f"ZIP directory not found: {ZIP_DIR}")

    series, failed_days = build_ofi_from_available_zips()

    # Support incremental runs: keep previously built zip-derived OFI and append new ZIP batches.
    if OUT_FILE_2021_2024.exists():
        existing_zip_ofi = _load_ofi_file(OUT_FILE_2021_2024)
        existing_series = existing_zip_ofi.set_index("timestamp")["ofi"].astype(np.float64)
        series = pd.concat([existing_series, series])
        series = series.groupby(series.index).mean().sort_index()

    _save_series(series, OUT_FILE_2021_2024)

    merge_full_horizon(
        ofi_2021_2024_path=OUT_FILE_2021_2024,
        ofi_2025_2026_path=EXISTING_OFI_2025_2026,
        out_path=OUT_FILE_FULL,
    )

    if failed_days:
        logger.warning("Days failed/skipped (%s): %s", len(failed_days), ", ".join(failed_days[:30]))
        if len(failed_days) > 30:
            logger.warning("... and %s more failed/skipped days", len(failed_days) - 30)


if __name__ == "__main__":
    main()