"""Analyze external baseline entry characteristics with OFI and HMM regime context."""

from __future__ import annotations

import argparse
import json
import logging
import math
from bisect import bisect_left, bisect_right, insort
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASELINE_CSV = Path("inputs/external_baseline/test3_baseline_hmm_ofi_bars.csv")
DEFAULT_OFI_CSV = Path("execution_research/data/ofi_15min_2021-01-01_2026-04-13.csv")
DEFAULT_HMM_CSV = Path("execution_research/inputs/hmm/hmm_regime_history.csv")
DEFAULT_OUT_JSON = Path("execution_research/results/baseline_analysis.json")


def _resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _to_rel_display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")


def _require_columns(df: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def _to_utc(series: pd.Series, col_name: str, label: str) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    invalid = int(ts.isna().sum())
    if invalid > 0:
        raise ValueError(f"{label}.{col_name} has {invalid} invalid UTC timestamps")
    return ts


def _to_numeric(series: pd.Series, col_name: str, label: str) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    invalid = int(out.isna().sum())
    if invalid > 0:
        raise ValueError(f"{label}.{col_name} has {invalid} non-numeric values")
    finite_mask = np.isfinite(out.to_numpy(dtype=np.float64))
    non_finite = int((~finite_mask).sum())
    if non_finite > 0:
        raise ValueError(f"{label}.{col_name} has {non_finite} non-finite values")
    return out.astype(np.float64)


def _load_baseline(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = ["timestamp", "signal", "position", "pnl_bar", "equity", "baseline_size"]
    _require_columns(raw, required, "baseline")

    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = _to_utc(raw["timestamp"], "timestamp", "baseline")
    out["signal"] = _to_numeric(raw["signal"], "signal", "baseline")
    out["position"] = _to_numeric(raw["position"], "position", "baseline")
    out["pnl_bar"] = _to_numeric(raw["pnl_bar"], "pnl_bar", "baseline")
    out["equity"] = _to_numeric(raw["equity"], "equity", "baseline")
    out["baseline_size"] = _to_numeric(raw["baseline_size"], "baseline_size", "baseline")

    dup = int(out.duplicated(subset=["timestamp"]).sum())
    if dup > 0:
        raise ValueError(f"baseline has duplicate timestamps: {dup}")

    return out.sort_values("timestamp").reset_index(drop=True)


def _load_ofi(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = ["timestamp", "ofi"]
    _require_columns(raw, required, "ofi")

    out = pd.DataFrame(index=raw.index)
    out["ofi_timestamp"] = _to_utc(raw["timestamp"], "timestamp", "ofi")
    out["ofi"] = _to_numeric(raw["ofi"], "ofi", "ofi")

    dup = int(out.duplicated(subset=["ofi_timestamp"]).sum())
    if dup > 0:
        raise ValueError(f"ofi has duplicate timestamps: {dup}")

    return out.sort_values("ofi_timestamp").reset_index(drop=True)


def _load_hmm(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = ["timestamp", "state", "regime_label", "confidence"]
    _require_columns(raw, required, "hmm")

    out = pd.DataFrame(index=raw.index)
    out["hmm_timestamp"] = _to_utc(raw["timestamp"], "timestamp", "hmm")
    out["state"] = _to_numeric(raw["state"], "state", "hmm")
    out["regime_label"] = raw["regime_label"].astype(str)
    out["confidence"] = _to_numeric(raw["confidence"], "confidence", "hmm")

    dup = int(out.duplicated(subset=["hmm_timestamp"]).sum())
    if dup > 0:
        raise ValueError(f"hmm has duplicate timestamps: {dup}")

    return out.sort_values("hmm_timestamp").reset_index(drop=True)


def _merge_asof_backward(baseline: pd.DataFrame, ofi: pd.DataFrame, hmm: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge_asof(
        baseline,
        ofi,
        left_on="timestamp",
        right_on="ofi_timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    merged = pd.merge_asof(
        merged,
        hmm,
        left_on="timestamp",
        right_on="hmm_timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    missing_ofi = int(merged["ofi"].isna().sum())
    if missing_ofi > 0:
        first_ts = merged.loc[merged["ofi"].isna(), "timestamp"].iloc[0]
        raise ValueError(
            "As-of OFI join has missing rows. "
            f"missing_rows={missing_ofi}, first_missing_timestamp={first_ts.isoformat()}"
        )

    missing_regime = int(merged["regime_label"].isna().sum())
    if missing_regime > 0:
        first_ts = merged.loc[merged["regime_label"].isna(), "timestamp"].iloc[0]
        raise ValueError(
            "As-of HMM join has missing rows. "
            f"missing_rows={missing_regime}, first_missing_timestamp={first_ts.isoformat()}"
        )

    lookahead_ofi = merged["ofi_timestamp"] > merged["timestamp"]
    if bool(lookahead_ofi.fillna(False).any()):
        raise ValueError("Look-ahead detected in OFI as-of join")

    lookahead_hmm = merged["hmm_timestamp"] > merged["timestamp"]
    if bool(lookahead_hmm.fillna(False).any()):
        raise ValueError("Look-ahead detected in HMM as-of join")

    return merged


def _rolling_percentile_rank(values: np.ndarray, window: int) -> np.ndarray:
    if window < 1:
        raise ValueError("window must be >= 1")

    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    sorted_window: list[float] = []
    queue: deque[float] = deque()

    for i, val in enumerate(values):
        v = float(val)
        if not math.isfinite(v):
            queue.append(np.nan)
        else:
            insort(sorted_window, v)
            queue.append(v)

        if len(queue) > window:
            oldest = queue.popleft()
            if math.isfinite(oldest):
                idx = bisect_left(sorted_window, oldest)
                if idx >= len(sorted_window):
                    raise RuntimeError("Internal rolling-window state corrupted")
                sorted_window.pop(idx)

        if math.isfinite(v):
            n = len(sorted_window)
            if n <= 0:
                continue
            left = bisect_left(sorted_window, v)
            right = bisect_right(sorted_window, v)
            # Average-rank percentile in [0, 100], computed only from historical window up to current bar.
            out[i] = ((left + right + 1.0) / (2.0 * n)) * 100.0

    return out


def _pct_stats(series: pd.Series) -> dict[str, float]:
    vals = pd.to_numeric(series, errors="coerce").dropna().astype(np.float64)
    if vals.empty:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }

    return {
        "mean": float(vals.mean()),
        "median": float(vals.median()),
        "p25": float(vals.quantile(0.25)),
        "p75": float(vals.quantile(0.75)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def _summarize_group(group: pd.DataFrame) -> dict[str, Any]:
    n = int(len(group))
    if n == 0:
        return {
            "entry_count": 0,
            "ofi_pct_rank_distribution": _pct_stats(pd.Series(dtype=np.float64)),
            "regime_distribution": {},
            "hit_rate": float("nan"),
            "avg_pnl_bar_per_trade": float("nan"),
        }

    hit_rate = float((group["pnl_bar"] > 0.0).mean())
    avg_pnl_bar = float(pd.to_numeric(group["pnl_bar"], errors="coerce").mean())

    regime_dist = (
        group["regime_entry"].astype(str).value_counts().sort_index().astype(int).to_dict()
    )

    return {
        "entry_count": n,
        "ofi_pct_rank_distribution": _pct_stats(group["ofi_pct_rank"]),
        "regime_distribution": regime_dist,
        "hit_rate": hit_rate,
        "avg_pnl_bar_per_trade": avg_pnl_bar,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def _log_group(name: str, summary: dict[str, Any]) -> None:
    logger.info("===== %s =====", name)
    logger.info("Entry count: %s", summary["entry_count"])

    pct = summary["ofi_pct_rank_distribution"]
    logger.info(
        "OFI pct-rank: mean=%.4f median=%.4f p25=%.4f p75=%.4f min=%.4f max=%.4f",
        float(pct["mean"]),
        float(pct["median"]),
        float(pct["p25"]),
        float(pct["p75"]),
        float(pct["min"]),
        float(pct["max"]),
    )
    logger.info("Hit rate (pnl_bar > 0): %.6f", float(summary["hit_rate"]))
    logger.info("Average pnl_bar per trade: %.8f", float(summary["avg_pnl_bar_per_trade"]))

    regime_dist = summary["regime_distribution"]
    if not regime_dist:
        logger.info("Regime distribution: <empty>")
    else:
        logger.info("Regime distribution:")
        for regime, count in regime_dist.items():
            logger.info("  %s: %s", regime, int(count))


def analyze_baseline(
    baseline_csv: Path,
    ofi_csv: Path,
    hmm_csv: Path,
    out_json: Path,
    rolling_window: int = 672,
) -> dict[str, Any]:
    _require_file(baseline_csv, "Baseline")
    _require_file(ofi_csv, "OFI")
    _require_file(hmm_csv, "HMM")

    logger.info("Loading baseline CSV: %s", baseline_csv)
    baseline = _load_baseline(baseline_csv)
    logger.info("Loading OFI CSV: %s", ofi_csv)
    ofi = _load_ofi(ofi_csv)
    logger.info("Loading HMM CSV: %s", hmm_csv)
    hmm = _load_hmm(hmm_csv)

    logger.info("Applying backward as-of joins (OFI + HMM) with no look-ahead")
    merged = _merge_asof_backward(baseline=baseline, ofi=ofi, hmm=hmm)

    merged["ofi_entry"] = merged["ofi"].astype(np.float64)
    merged["regime_entry"] = merged["regime_label"].astype(str)

    logger.info("Computing rolling OFI percentile rank with window=%s bars", rolling_window)
    merged["ofi_pct_rank"] = _rolling_percentile_rank(
        merged["ofi_entry"].to_numpy(dtype=np.float64),
        window=int(rolling_window),
    )

    long_entries = merged.loc[np.isclose(merged["signal"], 1.0)].copy()
    short_entries = merged.loc[np.isclose(merged["signal"], -1.0)].copy()

    logger.info("Total baseline bars: %s", len(merged))
    logger.info("Total LONG entries: %s", len(long_entries))
    logger.info("Total SHORT entries: %s", len(short_entries))

    long_summary = _summarize_group(long_entries)
    short_summary = _summarize_group(short_entries)

    _log_group("LONG", long_summary)
    _log_group("SHORT", short_summary)

    result = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": {
            "baseline_csv": _to_rel_display(baseline_csv),
            "ofi_csv": _to_rel_display(ofi_csv),
            "hmm_csv": _to_rel_display(hmm_csv),
        },
        "join_method": "merge_asof_backward",
        "rolling_window_bars": int(rolling_window),
        "row_counts": {
            "baseline_rows": int(len(merged)),
            "long_entries": int(len(long_entries)),
            "short_entries": int(len(short_entries)),
            "total_entries": int(len(long_entries) + len(short_entries)),
        },
        "groups": {
            "LONG": long_summary,
            "SHORT": short_summary,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(result), f, indent=2)

    logger.info("Saved baseline analysis JSON: %s", out_json)
    return result


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze baseline entries with OFI and HMM regime context")
    parser.add_argument("--baseline-csv", type=str, default=str(DEFAULT_BASELINE_CSV))
    parser.add_argument("--ofi-csv", type=str, default=str(DEFAULT_OFI_CSV))
    parser.add_argument("--hmm-csv", type=str, default=str(DEFAULT_HMM_CSV))
    parser.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--rolling-window", type=int, default=672)
    return parser


def main() -> None:
    args = _cli_parser().parse_args()

    analyze_baseline(
        baseline_csv=_resolve_path(args.baseline_csv),
        ofi_csv=_resolve_path(args.ofi_csv),
        hmm_csv=_resolve_path(args.hmm_csv),
        out_json=_resolve_path(args.out_json),
        rolling_window=int(args.rolling_window),
    )


if __name__ == "__main__":
    main()
