"""Execution research backtest engine with strict no-look-ahead regime joins.

Supports combined momentum + OFI sign rule entry logic.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_LAYER2_DATASET = PROJECT_ROOT / "results" / "test3_layer2_dataset.csv"
DEFAULT_OFI_CSV = PROJECT_ROOT / "data" / "raw" / "ofi_15min_2025-10-01_2026-04-13.csv"
DEFAULT_BASELINE_CSV = EXECUTION_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"
DEFAULT_HMM_REGIME_CSV = EXECUTION_ROOT / "inputs" / "hmm" / "hmm_regime_history.csv"
DEFAULT_EXECUTION_CONFIG = EXECUTION_ROOT / "config" / "execution_params.json"


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestParams:
    p_long: float
    p_short: float
    window_bars: int
    atr_k: float


@dataclass
class BacktestConfig:
    base_size: float = 1.0
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    atr_window: int = 14
    periods_per_year: int = 365 * 24 * 4
    entry_regimes: tuple[str, ...] = ()
    exit_regimes: tuple[str, ...] = ("volatile_choppy", "quiet_ranging")
    regime_multipliers: dict[str, float] = field(
        default_factory=lambda: {
            "quiet_trending": 1.0,
            "volatile_trending": 0.75,
            "quiet_ranging": 0.0,
            "volatile_choppy": 0.0,
        }
    )
    use_momentum: bool = False
    allow_proxy_regime_fallback: bool = False
    require_full_ofi_coverage: bool = True
    require_full_regime_coverage: bool = True
    proxy_regime_map: dict[str, str] = field(
        default_factory=lambda: {
            "funding_and_basis": "quiet_trending",
            "funding_only": "volatile_trending",
            "basis_only": "volatile_choppy",
            "other": "quiet_ranging",
        }
    )


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    regime_source: str


@dataclass
class BacktestResult:
    bars: pd.DataFrame
    metrics: dict[str, Any]


def _resolve_path(path: str | Path | None, default: Path | None = None) -> Path | None:
    if path is None:
        return default
    p = Path(path)
    if p.is_absolute():
        return p

    if p.parts and str(p.parts[0]).lower() == "execution_research":
        return (PROJECT_ROOT / p).resolve()

    exec_candidate = (EXECUTION_ROOT / p).resolve()
    repo_candidate = (PROJECT_ROOT / p).resolve()

    if exec_candidate.exists() or not repo_candidate.exists():
        return exec_candidate
    return repo_candidate


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def load_execution_config(config_path: str | Path = DEFAULT_EXECUTION_CONFIG) -> dict[str, Any]:
    cfg_path = _resolve_path(config_path)
    if cfg_path is None or not cfg_path.exists():
        raise FileNotFoundError(f"Execution config not found: {cfg_path}")
    return _read_json(cfg_path)


def _to_utc_timestamp(series: pd.Series, col_name: str) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    invalid = int(ts.isna().sum())
    if invalid > 0:
        raise ValueError(f"Column '{col_name}' contains {invalid} invalid UTC timestamps")
    return ts


def _to_numeric(series: pd.Series, col_name: str) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    invalid = int(out.isna().sum())
    if invalid > 0:
        raise ValueError(f"Column '{col_name}' contains {invalid} non-numeric values")
    return out.astype(np.float64)


def _to_bool_flag(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    numeric = pd.to_numeric(series, errors="coerce")
    return (numeric.fillna(0.0) != 0.0).astype(bool)


def _normalize_base_layer2(layer2_df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "l1_size_multiplier",
        "l2_size_multiplier",
    ]
    missing = [c for c in required if c not in layer2_df.columns]
    if missing:
        raise ValueError(f"Layer2 dataset missing required columns: {missing}")

    out = pd.DataFrame(index=layer2_df.index)
    out["timestamp"] = _to_utc_timestamp(layer2_df["timestamp"], "layer2.timestamp")

    for col in ["open", "high", "low", "close", "l1_size_multiplier", "l2_size_multiplier"]:
        out[col] = _to_numeric(layer2_df[col], f"layer2.{col}")

    if "regime_funding_and_oi" in layer2_df.columns:
        out["regime_funding_and_oi"] = _to_bool_flag(layer2_df["regime_funding_and_oi"])
    else:
        out["regime_funding_and_oi"] = False

    if "regime_basis_extreme" in layer2_df.columns:
        out["regime_basis_extreme"] = _to_bool_flag(layer2_df["regime_basis_extreme"])
    else:
        out["regime_basis_extreme"] = False

    if "regime" in layer2_df.columns:
        out["regime"] = layer2_df["regime"].astype(str)

    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _load_ofi(ofi_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(ofi_path)
    if raw.empty:
        raise ValueError(f"OFI CSV is empty: {ofi_path}")
    if "timestamp" not in raw.columns or "ofi" not in raw.columns:
        raise ValueError(f"OFI CSV must include timestamp and ofi: {ofi_path}")

    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = _to_utc_timestamp(raw["timestamp"], "ofi.timestamp")
    out["ofi"] = _to_numeric(raw["ofi"], "ofi.ofi")
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _load_baseline_optional(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None

    raw = pd.read_csv(path)
    if raw.empty or "timestamp" not in raw.columns:
        return None

    out = pd.DataFrame(index=raw.index)
    out["timestamp"] = _to_utc_timestamp(raw["timestamp"], "baseline.timestamp")

    if "signal" in raw.columns:
        out["baseline_signal"] = _to_numeric(raw["signal"], "baseline.signal")
    if "position" in raw.columns:
        out["baseline_position"] = _to_numeric(raw["position"], "baseline.position")

    if "baseline_signal" not in out.columns and "baseline_position" not in out.columns:
        return None

    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _infer_proxy_regime(
    frame: pd.DataFrame,
    proxy_regime_map: dict[str, str],
) -> pd.Series:
    funding = _to_bool_flag(frame["regime_funding_and_oi"])
    basis = _to_bool_flag(frame["regime_basis_extreme"])

    regime = np.where(
        funding & basis,
        proxy_regime_map.get("funding_and_basis", "quiet_trending"),
        np.where(
            funding & (~basis),
            proxy_regime_map.get("funding_only", "volatile_trending"),
            np.where(
                (~funding) & basis,
                proxy_regime_map.get("basis_only", "volatile_choppy"),
                proxy_regime_map.get("other", "quiet_ranging"),
            ),
        ),
    )
    return pd.Series(regime, index=frame.index, dtype="object")


def _load_regime_history(regime_path: Path, regime_column: str) -> pd.DataFrame:
    raw = pd.read_csv(regime_path)
    if raw.empty:
        raise ValueError(f"Regime CSV is empty: {regime_path}")
    if "timestamp" not in raw.columns:
        raise ValueError(f"Regime CSV must include timestamp column: {regime_path}")
    if regime_column not in raw.columns:
        raise ValueError(
            f"Regime CSV missing required regime column '{regime_column}': {regime_path}"
        )

    out = pd.DataFrame(index=raw.index)
    out["regime_history_timestamp"] = _to_utc_timestamp(raw["timestamp"], "regime.timestamp")
    out["regime"] = raw[regime_column].astype(str)

    if "state" in raw.columns:
        out["state"] = raw["state"]
    if "confidence" in raw.columns:
        out["regime_confidence"] = _to_numeric(raw["confidence"], "regime.confidence")

    out = out.drop_duplicates(subset=["regime_history_timestamp"], keep="last")
    out = out.sort_values("regime_history_timestamp").reset_index(drop=True)
    return out


def _merge_regime_history_asof(
    bars: pd.DataFrame,
    regime_history: pd.DataFrame,
    require_full_regime_coverage: bool,
) -> pd.DataFrame:
    merged = pd.merge_asof(
        bars.sort_values("timestamp"),
        regime_history.sort_values("regime_history_timestamp"),
        left_on="timestamp",
        right_on="regime_history_timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    future_mask = merged["regime_history_timestamp"] > merged["timestamp"]
    if bool(future_mask.fillna(False).any()):
        raise ValueError("Detected look-ahead in HMM regime join (future timestamp assigned)")

    missing = int(merged["regime"].isna().sum())
    if require_full_regime_coverage and missing > 0:
        first_missing_ts = merged.loc[merged["regime"].isna(), "timestamp"].iloc[0]
        raise ValueError(
            "HMM regime as-of join produced missing labels. "
            f"missing_rows={missing}, first_missing_timestamp={first_missing_ts.isoformat()}"
        )

    return merged.reset_index(drop=True)


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    if window < 2:
        raise ValueError("ATR window must be >= 2")

    high = _to_numeric(df["high"], "high")
    low = _to_numeric(df["low"], "low")
    close = _to_numeric(df["close"], "close")

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean().astype(np.float64)


def load_execution_dataset(
    layer2_dataset_csv: str | Path = DEFAULT_LAYER2_DATASET,
    ofi_csv: str | Path = DEFAULT_OFI_CSV,
    baseline_csv: str | Path | None = DEFAULT_BASELINE_CSV,
    regime_csv: str | Path | None = DEFAULT_HMM_REGIME_CSV,
    regime_column: str = "regime_label",
    execution_cfg: BacktestConfig | None = None,
    require_baseline: bool = True,
) -> LoadedDataset:
    cfg = execution_cfg or BacktestConfig()

    layer2_path = _resolve_path(layer2_dataset_csv)
    ofi_path = _resolve_path(ofi_csv)
    baseline_path = _resolve_path(baseline_csv, None)
    regime_path = _resolve_path(regime_csv, None)

    if layer2_path is None or not layer2_path.exists():
        raise FileNotFoundError(f"Layer2 dataset not found: {layer2_path}")
    if ofi_path is None or not ofi_path.exists():
        raise FileNotFoundError(f"OFI CSV not found: {ofi_path}")

    base_df = _normalize_base_layer2(pd.read_csv(layer2_path))
    ofi_df = _load_ofi(ofi_path)

    frame = base_df.merge(ofi_df, on="timestamp", how="left")

    missing_ofi = int(frame["ofi"].isna().sum())
    if cfg.require_full_ofi_coverage and missing_ofi > 0:
        first_missing_ts = frame.loc[frame["ofi"].isna(), "timestamp"].iloc[0]
        raise ValueError(
            "OFI alignment is incomplete after timestamp join. "
            f"missing_rows={missing_ofi}, first_missing_timestamp={first_missing_ts.isoformat()}"
        )

    if require_baseline and (baseline_path is None or not baseline_path.exists()):
        raise FileNotFoundError(
            "Baseline CSV is required but missing. "
            "Expected under execution_research/inputs/external_baseline/"
        )

    baseline_df = _load_baseline_optional(baseline_path) if baseline_path is not None else None
    if require_baseline and baseline_df is None:
        raise ValueError(f"Baseline CSV missing required columns (timestamp + signal/position): {baseline_path}")
    if baseline_df is not None:
        frame = frame.merge(baseline_df, on="timestamp", how="left")

    regime_source = ""

    if regime_path is not None and regime_path.exists():
        regime_history = _load_regime_history(regime_path, regime_column)
        frame = _merge_regime_history_asof(
            bars=frame,
            regime_history=regime_history,
            require_full_regime_coverage=cfg.require_full_regime_coverage,
        )
        regime_source = f"hmm_asof_backward:{regime_path.name}"
    elif cfg.allow_proxy_regime_fallback:
        LOGGER.warning(
            "HMM regime history file is missing; using proxy fallback regime mapping. "
            "This mode is NOT valid for final evaluation."
        )
        frame["regime"] = _infer_proxy_regime(frame, proxy_regime_map=cfg.proxy_regime_map)
        frame["regime_history_timestamp"] = pd.NaT
        regime_source = "proxy_fallback"
    else:
        raise FileNotFoundError(
            "HMM regime history CSV not found. Provide execution_research/inputs/hmm/hmm_regime_history.csv "
            "or enable proxy fallback explicitly for non-final exploratory runs."
        )

    frame["timestamp"] = _to_utc_timestamp(frame["timestamp"], "frame.timestamp")
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    frame = frame.reset_index(drop=True)

    frame["atr"] = compute_atr(frame, window=cfg.atr_window)
    frame["forward_return_1"] = frame["close"].shift(-1) / frame["close"] - 1.0

    if "ofi" not in frame.columns:
        raise ValueError("Merged execution dataset has no ofi column")

    return LoadedDataset(frame=frame, regime_source=regime_source)


def slice_timeframe(
    frame: pd.DataFrame,
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
) -> pd.DataFrame:
    out = frame.copy()
    if start is not None:
        ts_start = pd.Timestamp(start, tz="UTC")
        out = out.loc[out["timestamp"] >= ts_start]
    if end is not None:
        ts_end = pd.Timestamp(end, tz="UTC")
        out = out.loc[out["timestamp"] <= ts_end]
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(-drawdown.min() * 100.0)


def _annualized_return(equity: pd.Series, periods_per_year: int) -> float:
    if equity.empty:
        return float("nan")
    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    n = int(len(equity))
    if start <= 0 or end <= 0 or n <= 1:
        return float("nan")
    years = n / float(periods_per_year)
    if years <= 0:
        return float("nan")
    return float((end / start) ** (1.0 / years) - 1.0)


def _annualized_sharpe(returns: pd.Series, periods_per_year: int) -> float:
    ret = pd.to_numeric(returns, errors="coerce").dropna().astype(np.float64)
    if ret.empty:
        return float("nan")
    std = float(ret.std(ddof=1))
    if not math.isfinite(std) or std <= 0:
        return float("nan")
    return float(ret.mean() / std * math.sqrt(periods_per_year))


def _count_trade_starts(position_like: pd.Series) -> int:
    pos = pd.to_numeric(position_like, errors="coerce").fillna(0.0)
    active = pos != 0.0
    prev_active = active.shift(1).fillna(False)
    prev_sign = np.sign(pos.shift(1).fillna(0.0))
    curr_sign = np.sign(pos)

    starts = active & ((~prev_active) | (curr_sign != prev_sign))
    return int(starts.sum())


def run_backtest(
    frame: pd.DataFrame,
    params: BacktestParams,
    config: BacktestConfig | None = None,
    equity_start: float = 100_000.0,
    regime_source: str = "unknown",
) -> BacktestResult:
    """Run bar-by-bar trend-following backtest using momentum + OFI sign rule."""
    cfg = config or BacktestConfig()

    df = frame.copy().sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        return BacktestResult(bars=df, metrics={"status": "EMPTY", "n_bars": 0})

    for required in ["timestamp", "close", "high", "low", "ofi", "atr", "regime"]:
        if required not in df.columns:
            raise ValueError(f"Input frame missing required column: {required}")

    n = len(df)

    position_arr = np.zeros(n, dtype=np.float64)
    size_arr = np.zeros(n, dtype=np.float64)
    entry_signal_arr = np.zeros(n, dtype=np.int8)
    entry_flag_arr = np.zeros(n, dtype=bool)
    exit_flag_arr = np.zeros(n, dtype=bool)
    pnl_arr = np.zeros(n, dtype=np.float64)
    ret_arr = np.full(n, np.nan, dtype=np.float64)
    equity_arr = np.zeros(n, dtype=np.float64)
    stop_arr = np.full(n, np.nan, dtype=np.float64)
    trade_id_arr = np.full(n, np.nan, dtype=np.float64)
    entry_price_arr = np.full(n, np.nan, dtype=np.float64)
    entry_atr_arr = np.full(n, np.nan, dtype=np.float64)
    l1_arr = np.full(n, np.nan, dtype=np.float64)
    l2_arr = np.full(n, np.nan, dtype=np.float64)
    m_regime_arr = np.full(n, np.nan, dtype=np.float64)
    exit_reason_arr: list[str] = ["" for _ in range(n)]

    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    high = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    low = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    atr = pd.to_numeric(df["atr"], errors="coerce").to_numpy(dtype=np.float64)
    ofi = pd.to_numeric(df["ofi"], errors="coerce").to_numpy(dtype=np.float64)

    l1_mult = pd.to_numeric(df["l1_size_multiplier"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    l2_mult = pd.to_numeric(df["l2_size_multiplier"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    regime_vals = df["regime"].astype(str).to_numpy()

    # Hitung EMA 2 untuk momentum
    ema2 = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        ema2[1] = close[1]
        alpha = 2.0 / 3.0
        for j in range(2, n):
            ema2[j] = alpha * close[j] + (1.0 - alpha) * ema2[j - 1]

    equity = float(equity_start)
    position = 0.0
    stop_price = float("nan")
    current_trade_id = 0
    active_trade_id: int | None = None
    active_entry_price = float("nan")
    active_entry_atr = float("nan")

    trade_entries = 0

    fee_total_bps = float(cfg.fee_bps + cfg.slippage_bps)

    # --- bar-by-bar loop ---
    for i in range(n):
        px_close = close[i]
        px_high = high[i]
        px_low = low[i]
        regime = str(regime_vals[i])

        if not math.isfinite(px_close):
            equity_arr[i] = equity
            continue

        l1 = l1_mult[i] if math.isfinite(l1_mult[i]) else 1.0
        l2 = l2_mult[i] if math.isfinite(l2_mult[i]) else 1.0
        m_regime = float(cfg.regime_multipliers.get(regime, 0.0))

        l1_arr[i] = l1
        l2_arr[i] = l2
        m_regime_arr[i] = m_regime

        equity_before = equity
        pnl = 0.0

        # mark-to-market
        if i > 0 and position != 0.0 and math.isfinite(close[i - 1]):
            pnl += position * (px_close - close[i - 1])

        # --- exit logic ---
        if position != 0.0:
            exit_now = False
            exit_reason = ""

            if position > 0 and math.isfinite(stop_price) and math.isfinite(px_low) and px_low <= stop_price:
                pnl += position * (stop_price - px_close)
                exit_now = True
                exit_reason = "stop_loss"
            elif position < 0 and math.isfinite(stop_price) and math.isfinite(px_high) and px_high >= stop_price:
                pnl += position * (stop_price - px_close)
                exit_now = True
                exit_reason = "stop_loss"
            elif regime in cfg.exit_regimes:
                exit_now = True
                exit_reason = "regime_exit"

            if exit_now:
                notional = abs(position) * abs(px_close)
                if fee_total_bps > 0.0 and math.isfinite(notional):
                    pnl -= notional * fee_total_bps / 10_000.0

                position = 0.0
                stop_price = float("nan")
                active_trade_id = None
                active_entry_price = float("nan")
                active_entry_atr = float("nan")

                exit_flag_arr[i] = True
                exit_reason_arr[i] = exit_reason

        # --- entry logic (momentum + OFI sign rule) ---
        if position == 0.0:
            side = 0

            # Hitung momentum: (close - ema2) / close
            if i >= 2 and math.isfinite(ema2[i]) and math.isfinite(close[i]):
                momentum = (close[i] - ema2[i]) / close[i]
            else:
                momentum = 0.0

            # Sinyal berdasarkan arah momentum dan OFI
            # LONG jika momentum positif DAN ofi positif
            # SHORT jika momentum negatif DAN ofi negatif
            entry_allowed = (len(cfg.entry_regimes) == 0) or (regime in cfg.entry_regimes)
            
            if entry_allowed and math.isfinite(ofi[i]) and math.isfinite(momentum):
                if momentum > 0 and ofi[i] > 0:
                    side = 1
                elif momentum < 0 and ofi[i] < 0:
                    side = -1

            if side != 0:
                raw_size = float(cfg.base_size) * m_regime * l1 * l2
                if math.isfinite(raw_size) and raw_size > 0 and math.isfinite(atr[i]) and atr[i] > 0:
                    position = float(side) * raw_size
                    active_entry_price = px_close
                    active_entry_atr = atr[i]

                    stop_distance = params.atr_k * active_entry_atr
                    stop_price = (
                        active_entry_price - stop_distance
                        if side > 0
                        else active_entry_price + stop_distance
                    )

                    current_trade_id += 1
                    active_trade_id = current_trade_id
                    trade_entries += 1

                    entry_flag_arr[i] = True
                    entry_signal_arr[i] = int(side)

                    notional = abs(position) * abs(px_close)
                    if fee_total_bps > 0.0 and math.isfinite(notional):
                        pnl -= notional * fee_total_bps / 10_000.0

        equity = equity_before + pnl

        pnl_arr[i] = pnl
        ret_arr[i] = pnl / equity_before if equity_before != 0 else np.nan
        equity_arr[i] = equity
        position_arr[i] = position
        size_arr[i] = abs(position)
        stop_arr[i] = stop_price
        trade_id_arr[i] = float(active_trade_id) if active_trade_id is not None else np.nan
        entry_price_arr[i] = active_entry_price
        entry_atr_arr[i] = active_entry_atr

    out = df.copy()
    out["entry_signal"] = entry_signal_arr.astype(int)
    out["entry_flag"] = entry_flag_arr.astype(bool)
    out["exit_flag"] = exit_flag_arr.astype(bool)
    out["exit_reason"] = pd.Series(exit_reason_arr, dtype="object")
    out["position"] = position_arr
    out["size_abs"] = size_arr
    out["entry_price"] = entry_price_arr
    out["entry_atr"] = entry_atr_arr
    out["stop_price"] = stop_arr
    out["trade_id"] = pd.Series(trade_id_arr).astype("Int64")
    out["l1_mult_used"] = l1_arr
    out["l2_mult_used"] = l2_arr
    out["m_regime_used"] = m_regime_arr
    out["pnl_bar"] = pnl_arr
    out["strategy_return"] = ret_arr
    out["equity"] = equity_arr

    # Handle baseline reference
    if "baseline_position" in out.columns:
        baseline_ref = out["baseline_position"].fillna(0.0)
    elif "baseline_signal" in out.columns:
        baseline_ref = out["baseline_signal"].fillna(0.0)
    else:
        baseline_ref = pd.Series(np.nan, index=out.index, dtype=np.float64)

    baseline_trades = _count_trade_starts(baseline_ref) if baseline_ref.notna().any() else 0
    candidate_trades = int(trade_entries)

    trade_drop_pct = float("nan")
    if baseline_trades > 0:
        trade_drop_pct = float((1.0 - candidate_trades / baseline_trades) * 100.0)

    mdd_pct = _max_drawdown_pct(out["equity"])
    ann_return = _annualized_return(out["equity"], periods_per_year=cfg.periods_per_year)
    sharpe = _annualized_sharpe(out["strategy_return"], periods_per_year=cfg.periods_per_year)

    calmar = float("nan")
    if math.isfinite(ann_return) and math.isfinite(mdd_pct) and mdd_pct > 0:
        calmar = float(ann_return / (mdd_pct / 100.0))

    metrics = {
        "n_bars": int(len(out)),
        "n_trades": candidate_trades,
        "baseline_trades": int(baseline_trades),
        "trade_drop_pct": trade_drop_pct,
        "annual_return": ann_return,
        "sharpe": sharpe,
        "max_drawdown_pct": mdd_pct,
        "calmar": calmar,
        "equity_start": float(equity_start),
        "equity_end": float(out["equity"].iloc[-1]) if not out.empty else float(equity_start),
        "regime_source": regime_source,
        "p_long": float(params.p_long),
        "p_short": float(params.p_short),
        "window_bars": int(params.window_bars),
        "atr_k": float(params.atr_k),
        "use_momentum": cfg.use_momentum,
    }

    return BacktestResult(bars=out, metrics=metrics)


def _build_backtest_config_from_pipeline(payload: dict[str, Any]) -> BacktestConfig:
    execution = payload.get("execution", {})
    return BacktestConfig(
        base_size=float(execution.get("base_size", 1.0)),
        fee_bps=float(execution.get("fee_bps", 0.0)),
        slippage_bps=float(execution.get("slippage_bps", 0.0)),
        atr_window=int(execution.get("atr_window", 14)),
        periods_per_year=int(execution.get("periods_per_year", 365 * 24 * 4)),
        entry_regimes=tuple(str(x) for x in execution.get("entry_regimes", [])),
        exit_regimes=tuple(str(x) for x in execution.get("exit_regimes", ["volatile_choppy", "quiet_ranging"])),
        use_momentum=bool(execution.get("use_momentum_confirmation", False)),
        regime_multipliers={
            str(k): float(v)
            for k, v in execution.get(
                "regime_multipliers",
                {
                    "quiet_trending": 1.0,
                    "volatile_trending": 0.75,
                    "quiet_ranging": 0.0,
                    "volatile_choppy": 0.0,
                },
            ).items()
        },
        allow_proxy_regime_fallback=bool(execution.get("allow_proxy_regime_fallback", False)),
        require_full_ofi_coverage=bool(execution.get("require_full_ofi_coverage", True)),
        require_full_regime_coverage=bool(execution.get("require_full_regime_coverage", True)),
        proxy_regime_map={
            str(k): str(v)
            for k, v in execution.get(
                "proxy_regime_map",
                {
                    "funding_and_basis": "quiet_trending",
                    "funding_only": "volatile_trending",
                    "basis_only": "volatile_choppy",
                    "other": "quiet_ranging",
                },
            ).items()
        },
    )


def _default_data_paths(payload: dict[str, Any]) -> dict[str, Any]:
    data = payload.get("data", {})
    return {
        "layer2_dataset_csv": data.get("layer2_dataset_csv", "../results/test3_layer2_dataset.csv"),
        "ofi_csv": data.get("ofi_csv", "../data/raw/ofi_15min_2025-10-01_2026-04-13.csv"),
        "baseline_csv": data.get(
            "baseline_csv",
            "inputs/external_baseline/test3_baseline_hmm_ofi_bars.csv",
        ),
        "regime_csv": data.get("regime_csv", "inputs/hmm/hmm_regime_history.csv"),
        "regime_column": data.get("regime_column", "regime_label"),
    }


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execution research standalone backtest")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXECUTION_CONFIG))
    parser.add_argument("--layer2-dataset", type=str, default=None)
    parser.add_argument("--ofi-csv", type=str, default=None)
    parser.add_argument("--baseline-csv", type=str, default=None)
    parser.add_argument("--regime-csv", type=str, default=None)
    parser.add_argument("--regime-column", type=str, default=None)

    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)

    parser.add_argument("--p-long", type=float, default=0.60)
    parser.add_argument("--p-short", type=float, default=0.40)
    parser.add_argument("--window-bars", type=int, default=192)
    parser.add_argument("--atr-k", type=float, default=2.0)
    parser.add_argument("--equity-start", type=float, default=100000.0)
    parser.add_argument(
        "--use-momentum",
        action="store_true",
        help="Require EMA2 momentum confirmation for entries",
    )
    parser.add_argument(
        "--allow-proxy-regime-fallback",
        action="store_true",
        help="Enable non-final proxy regime mapping when HMM regime history CSV is unavailable",
    )

    parser.add_argument("--out-bars", type=str, default=None)
    parser.add_argument("--out-metrics", type=str, default=None)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()

    payload = load_execution_config(args.config)
    cfg = _build_backtest_config_from_pipeline(payload)
    if args.use_momentum:
        cfg.use_momentum = True
    if args.allow_proxy_regime_fallback:
        cfg.allow_proxy_regime_fallback = True
    defaults = _default_data_paths(payload)

    layer2_dataset = args.layer2_dataset or defaults["layer2_dataset_csv"]
    ofi_csv = args.ofi_csv or defaults["ofi_csv"]
    baseline_csv = args.baseline_csv if args.baseline_csv is not None else defaults["baseline_csv"]
    regime_csv = args.regime_csv if args.regime_csv is not None else defaults["regime_csv"]
    regime_column = args.regime_column or defaults["regime_column"]

    loaded = load_execution_dataset(
        layer2_dataset_csv=layer2_dataset,
        ofi_csv=ofi_csv,
        baseline_csv=baseline_csv,
        regime_csv=regime_csv,
        regime_column=regime_column,
        execution_cfg=cfg,
    )
    LOGGER.info("Loaded dataset rows=%s regime_source=%s", len(loaded.frame), loaded.regime_source)
    frame = slice_timeframe(loaded.frame, start=args.start, end=args.end)

    params = BacktestParams(
        p_long=float(args.p_long),
        p_short=float(args.p_short),
        window_bars=int(args.window_bars),
        atr_k=float(args.atr_k),
    )
    result = run_backtest(
        frame=frame,
        params=params,
        config=cfg,
        equity_start=float(args.equity_start),
        regime_source=loaded.regime_source,
    )

    if args.out_bars:
        out_bars_path = _resolve_path(args.out_bars)
        assert out_bars_path is not None
        out_bars_path.parent.mkdir(parents=True, exist_ok=True)
        result.bars.to_csv(out_bars_path, index=False)

    if args.out_metrics:
        out_metrics_path = _resolve_path(args.out_metrics)
        assert out_metrics_path is not None
        out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with out_metrics_path.open("w", encoding="utf-8") as f:
            json.dump(result.metrics, f, indent=2)

    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()