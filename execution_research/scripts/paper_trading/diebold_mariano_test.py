"""Diebold-Mariano comparison utility for live vs backtest PnL series."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_SCRIPTS_DIR = SCRIPT_DIR.parent
if str(PARENT_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_SCRIPTS_DIR))

from statistical_tests import diebold_mariano_test


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
LOGGER = logging.getLogger(__name__)


def _resolve_execution_path(path: str | Path) -> Path:
    """Resolve path relative to execution_research unless already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (EXECUTION_ROOT / p).resolve()


def _extract_pnl_series(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Normalize input frame into timestamp + pnl_bar columns."""
    if "timestamp" not in df.columns:
        raise ValueError(f"{label} CSV missing timestamp column")

    out = pd.DataFrame()
    out["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    invalid_ts = int(out["timestamp"].isna().sum())
    if invalid_ts > 0:
        raise ValueError(f"{label} CSV has invalid timestamps: {invalid_ts}")

    if "pnl_bar" in df.columns:
        out["pnl_bar"] = pd.to_numeric(df["pnl_bar"], errors="coerce")
    elif "equity" in df.columns:
        equity = pd.to_numeric(df["equity"], errors="coerce")
        out["pnl_bar"] = equity.diff().fillna(0.0)
    else:
        raise ValueError(f"{label} CSV must include pnl_bar or equity column")

    invalid_pnl = int(out["pnl_bar"].isna().sum())
    if invalid_pnl > 0:
        raise ValueError(f"{label} CSV has invalid pnl values: {invalid_pnl}")

    return out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")


def run_dm_comparison(
    live_csv: Path,
    backtest_csv: Path,
    out_json: Path,
    h: int,
) -> dict[str, Any]:
    """Run DM test where losses are defined as negative bar PnL."""
    if not live_csv.exists():
        raise FileNotFoundError(f"Live CSV not found: {live_csv}")
    if not backtest_csv.exists():
        raise FileNotFoundError(f"Backtest CSV not found: {backtest_csv}")

    live_df = _extract_pnl_series(pd.read_csv(live_csv), label="live")
    bt_df = _extract_pnl_series(pd.read_csv(backtest_csv), label="backtest")

    joined = live_df.merge(bt_df, on="timestamp", how="inner", suffixes=("_live", "_backtest"))
    if joined.empty:
        raise ValueError("No overlapping timestamps between live and backtest series")

    loss_live = -joined["pnl_bar_live"]
    loss_backtest = -joined["pnl_bar_backtest"]

    dm = diebold_mariano_test(loss_a=loss_live, loss_b=loss_backtest, h=h)
    equivalent = bool(pd.notna(dm.get("pvalue")) and float(dm["pvalue"]) > 0.10)

    result = {
        "date_run_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "n_overlapping_bars": int(len(joined)),
        "dm_result": dm,
        "equivalence_gate": {
            "rule": "pvalue > 0.10",
            "pass": equivalent,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    LOGGER.info("Diebold-Mariano comparison completed with pvalue=%s", dm.get("pvalue"))
    return result


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diebold-Mariano live vs backtest comparison")
    parser.add_argument("--live-csv", type=str, default="results/live_pnl_bars.csv")
    parser.add_argument("--backtest-csv", type=str, default="results/selected_test_bars.csv")
    parser.add_argument("--out-json", type=str, default="results/diebold_mariano_result.json")
    parser.add_argument("--h", type=int, default=1)
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    out = run_dm_comparison(
        live_csv=_resolve_execution_path(args.live_csv),
        backtest_csv=_resolve_execution_path(args.backtest_csv),
        out_json=_resolve_execution_path(args.out_json),
        h=int(args.h),
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
