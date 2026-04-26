from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test3_layers.baseline_contract import validate_external_baseline_csv

LOGGER = logging.getLogger(__name__)

DEFAULT_BASELINE_CSV = (
    PROJECT_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"
)
DEFAULT_BASELINE_META = PROJECT_ROOT / "configs" / "baseline_lock" / "baseline_lock.meta.json"
DEFAULT_DATASET_CSV = PROJECT_ROOT / "results" / "test3_layer1_dataset.csv"
DEFAULT_ABLATION_CSV = PROJECT_ROOT / "results" / "test3_layer1_ablation.csv"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "test3_layer1_eval_config.json"

DEFAULT_OUT_JSON = PROJECT_ROOT / "results" / "test3_layer1_eval_true.json"
DEFAULT_OUT_METRICS = PROJECT_ROOT / "results" / "test3_layer1_eval_true_metrics.csv"
DEFAULT_OUT_SUMMARY = PROJECT_ROOT / "results" / "test3_layer1_eval_true_summary.md"

BASELINE_REQUIRED_CANONICAL = [
    "timestamp",
    "signal",
    "baseline_size",
    "position",
    "pnl_bar",
    "equity",
]

DATASET_REQUIRED_CANONICAL = [
    "timestamp",
    "l1_size_multiplier",
    "crowding_extreme",
]


@dataclass
class EvalConfig:
    periods_per_year: int = 365 * 24 * 4
    equity_start: float | None = None

    baseline_column_map: dict[str, str] = field(
        default_factory=lambda: {
            "timestamp": "timestamp",
            "signal": "signal",
            "baseline_size": "baseline_size",
            "position": "position",
            "pnl_bar": "pnl_bar",
            "equity": "equity",
        }
    )
    dataset_column_map: dict[str, str] = field(
        default_factory=lambda: {
            "timestamp": "timestamp",
            "l1_size_multiplier": "l1_size_multiplier",
            "crowding_extreme": "crowding_extreme",
        }
    )

    dataset_derived: dict[str, Any] = field(
        default_factory=lambda: {
            # Compatibility default: run_test3_layer1 outputs regime_funding_and_oi
            # and does not emit l1_size_multiplier/crowding_extreme directly.
            "l1_size_multiplier": {
                "source_col": "regime_funding_and_oi",
                "true_value": 1.0,
                "false_value": 0.5,
            },
            "crowding_extreme": {
                "source_col": "regime_funding_and_oi",
            },
        }
    )


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _to_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve_path(path_str: str | None, default: Path) -> Path:
    if path_str is None:
        return default
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_baseline_source_type(path: Path, source_type: str) -> str:
    normalized = source_type.strip().lower()
    if normalized not in {"auto", "external", "synthetic"}:
        raise ValueError(
            "baseline_source_type must be one of: auto, external, synthetic"
        )

    if normalized in {"external", "synthetic"}:
        return normalized

    display = _to_display_path(path).lower()
    if display.startswith("inputs/external_baseline/"):
        return "external"
    return "synthetic"


def _external_baseline_next_action() -> str:
    required = ", ".join(BASELINE_REQUIRED_CANONICAL)
    return (
        "Provide external baseline CSV at "
        f"{_to_display_path(DEFAULT_BASELINE_CSV)} with columns [{required}] "
        "using UTC timestamps sorted ascending, no duplicate timestamps, finite numeric values, "
        "and baseline_size >= 0; then rerun Layer 1 evaluation."
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _build_blocked_summary_md(
    status: str,
    reason: str,
    baseline_source_path: str,
    baseline_source_type: str,
    missing_or_invalid_fields: list[str],
    next_action: str,
) -> str:
    lines: list[str] = []
    lines.append("# Test 3 Layer 1 Evaluation Summary")
    lines.append("")
    lines.append("> **NON-RESEARCH-VALID / BLOCKED**")
    lines.append("")
    lines.append(f"- Date (UTC): {_utc_now_iso()}")
    lines.append(f"- Status: **{status}**")
    lines.append(f"- Reason: {reason}")
    lines.append(f"- baseline_source_path: {baseline_source_path}")
    lines.append(f"- baseline_source_type: {baseline_source_type}")
    lines.append("- research_validity: false")
    lines.append("")
    lines.append("## Missing Or Invalid Fields")
    lines.append("")
    for item in missing_or_invalid_fields:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Next Action")
    lines.append("")
    lines.append(f"- {next_action}")
    return "\n".join(lines)


def _write_blocked_external_artifacts(
    baseline_csv: Path,
    out_json: Path,
    out_metrics: Path,
    out_summary: Path,
    dataset_csv: Path,
    ablation_csv: Path,
    reason: str,
    missing_or_invalid_fields: list[str],
    external_contract_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    next_action = _external_baseline_next_action()
    baseline_source_path = _to_display_path(baseline_csv)

    out = {
        "test": "Test 3 Layer 1 Evaluation",
        "date_run_utc": _utc_now_iso(),
        "status": "BLOCKED_EXTERNAL_BASELINE",
        "reason": reason,
        "missing_or_invalid_fields": list(missing_or_invalid_fields),
        "next_action": next_action,
        "baseline_source_path": baseline_source_path,
        "baseline_source_type": "external",
        "research_validity": False,
        "provenance": {
            "baseline_source_path": baseline_source_path,
            "baseline_source_type": "external",
            "research_validity": False,
            "external_contract_report": external_contract_report,
        },
        "inputs": {
            "baseline_csv": baseline_source_path,
            "dataset_csv": _to_display_path(dataset_csv),
            "ablation_csv": _to_display_path(ablation_csv),
        },
    }

    _write_json(out_json, out)

    metrics_df = pd.DataFrame(
        [
            {
                "section": "status",
                "metric": "status",
                "value": "BLOCKED_EXTERNAL_BASELINE",
            },
            {
                "section": "status",
                "metric": "research_validity",
                "value": False,
            },
            {
                "section": "status",
                "metric": "reason",
                "value": reason,
            },
        ]
    )
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_metrics, index=False)

    summary_md = _build_blocked_summary_md(
        status="BLOCKED_EXTERNAL_BASELINE",
        reason=reason,
        baseline_source_path=baseline_source_path,
        baseline_source_type="external",
        missing_or_invalid_fields=missing_or_invalid_fields,
        next_action=next_action,
    )
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(summary_md, encoding="utf-8")

    return out


def _load_config(path: Path) -> EvalConfig:
    cfg = EvalConfig()
    if not path.exists():
        LOGGER.info("Eval config not found, using defaults: %s", path)
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Eval config must be a JSON object: {path}")

    if "periods_per_year" in raw:
        cfg.periods_per_year = int(raw["periods_per_year"])
    if "equity_start" in raw:
        v = raw["equity_start"]
        cfg.equity_start = None if v is None else float(v)

    if "baseline_column_map" in raw:
        m = raw["baseline_column_map"]
        if not isinstance(m, dict):
            raise ValueError("baseline_column_map must be an object")
        cfg.baseline_column_map = {str(k): str(v) for k, v in m.items()}

    if "dataset_column_map" in raw:
        m = raw["dataset_column_map"]
        if not isinstance(m, dict):
            raise ValueError("dataset_column_map must be an object")
        cfg.dataset_column_map = {str(k): str(v) for k, v in m.items()}

    if "dataset_derived" in raw:
        d = raw["dataset_derived"]
        if not isinstance(d, dict):
            raise ValueError("dataset_derived must be an object")
        cfg.dataset_derived = d

    return cfg


def _require_files(paths: list[Path]) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        missing_disp = ", ".join(_to_display_path(p) for p in missing)
        raise FileNotFoundError(f"Missing required input file(s): {missing_disp}")


def _coerce_utc_timestamp(series: pd.Series, col_name: str) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    invalid = int(ts.isna().sum())
    if invalid > 0:
        raise ValueError(f"Column '{col_name}' has {invalid} invalid UTC timestamps")
    return ts


def _coerce_finite_numeric(series: pd.Series, col_name: str) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    if out.isna().any():
        n = int(out.isna().sum())
        raise ValueError(f"Column '{col_name}' has {n} non-numeric values")

    finite_mask = np.isfinite(out.to_numpy(dtype=np.float64))
    if not bool(np.all(finite_mask)):
        n = int((~finite_mask).sum())
        raise ValueError(f"Column '{col_name}' has {n} non-finite values")

    return out.astype(np.float64)


def _to_bool_flag(series: pd.Series, col_name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        non_num = int(numeric.isna().sum())
        raise ValueError(
            f"Column '{col_name}' cannot be parsed as bool/int flag; {non_num} invalid rows"
        )
    return (numeric != 0).astype(bool)


def _require_explicit_mapping(
    mapping: dict[str, str],
    required_keys: list[str],
    mapping_name: str,
) -> None:
    missing_map = [k for k in required_keys if k not in mapping]
    if missing_map:
        raise ValueError(
            f"Missing explicit entries in {mapping_name}: {missing_map}. "
            "Provide explicit mapping in eval config."
        )


def _normalize_baseline_df(raw_df: pd.DataFrame, cfg: EvalConfig) -> pd.DataFrame:
    _require_explicit_mapping(
        mapping=cfg.baseline_column_map,
        required_keys=BASELINE_REQUIRED_CANONICAL,
        mapping_name="baseline_column_map",
    )

    missing_src: list[str] = []
    for canonical in BASELINE_REQUIRED_CANONICAL:
        src = cfg.baseline_column_map[canonical]
        if src not in raw_df.columns:
            missing_src.append(f"{canonical}<-{src}")

    if missing_src:
        raise ValueError(
            "baseline_lock.csv missing required mapped columns: "
            f"{missing_src}. "
            "Expected a bar-level baseline lock artifact with timestamp/signal/size/position/pnl/equity."
        )

    selected = {
        canonical: cfg.baseline_column_map[canonical]
        for canonical in BASELINE_REQUIRED_CANONICAL
    }

    df = raw_df[[selected[k] for k in BASELINE_REQUIRED_CANONICAL]].copy()
    df.columns = BASELINE_REQUIRED_CANONICAL

    df["timestamp"] = _coerce_utc_timestamp(df["timestamp"], "timestamp")
    df["baseline_size"] = _coerce_finite_numeric(df["baseline_size"], "baseline_size")
    df["position"] = _coerce_finite_numeric(df["position"], "position")
    df["pnl_bar"] = _coerce_finite_numeric(df["pnl_bar"], "pnl_bar")
    df["equity"] = _coerce_finite_numeric(df["equity"], "equity")

    if int(df.duplicated(subset=["timestamp"]).sum()) > 0:
        raise ValueError("baseline_lock.csv has duplicate timestamp rows")

    df = df.sort_values("timestamp").reset_index(drop=True)

    if len(df) < 10:
        raise ValueError("baseline_lock.csv has too few rows for evaluation")

    deltas_min = (
        df["timestamp"].diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
    )
    if len(deltas_min) > 0:
        med = float(np.median(deltas_min))
        if not np.isclose(med, 15.0, atol=1e-6):
            raise ValueError(
                f"baseline timestamp interval is not 15m (median={med:.6f}m)."
            )

    return df


def _derive_dataset_column(
    raw_df: pd.DataFrame,
    cfg: EvalConfig,
    canonical: str,
) -> pd.Series:
    deriv = cfg.dataset_derived.get(canonical)
    if not isinstance(deriv, dict):
        raise ValueError(
            f"Dataset missing required column '{canonical}'. "
            "Provide explicit dataset_column_map or dataset_derived in eval config."
        )

    source_col = deriv.get("source_col")
    if not source_col or source_col not in raw_df.columns:
        raise ValueError(
            f"dataset_derived.{canonical}.source_col is missing or not found in dataset: {source_col}"
        )

    src_series = raw_df[str(source_col)]

    if canonical == "crowding_extreme":
        return _to_bool_flag(src_series, f"dataset_derived.{canonical}.source_col")

    if canonical == "l1_size_multiplier":
        true_value = float(deriv.get("true_value", 1.0))
        false_value = float(deriv.get("false_value", 0.5))
        flags = _to_bool_flag(src_series, f"dataset_derived.{canonical}.source_col")
        return pd.Series(np.where(flags.to_numpy(), true_value, false_value), index=raw_df.index)

    raise ValueError(f"Unsupported dataset_derived key: {canonical}")


def _normalize_dataset_df(raw_df: pd.DataFrame, cfg: EvalConfig) -> pd.DataFrame:
    _require_explicit_mapping(
        mapping=cfg.dataset_column_map,
        required_keys=DATASET_REQUIRED_CANONICAL,
        mapping_name="dataset_column_map",
    )

    out = pd.DataFrame(index=raw_df.index)

    ts_src = cfg.dataset_column_map["timestamp"]
    if ts_src not in raw_df.columns:
        raise ValueError(
            f"Dataset timestamp mapping missing source column: timestamp<-{ts_src}"
        )
    out["timestamp"] = _coerce_utc_timestamp(raw_df[ts_src], "dataset.timestamp")

    for canonical in ["l1_size_multiplier", "crowding_extreme"]:
        src = cfg.dataset_column_map[canonical]
        if src in raw_df.columns:
            out[canonical] = raw_df[src]
        else:
            out[canonical] = _derive_dataset_column(raw_df, cfg, canonical)

    out["l1_size_multiplier"] = _coerce_finite_numeric(
        out["l1_size_multiplier"],
        "dataset.l1_size_multiplier",
    )
    if bool((out["l1_size_multiplier"] <= 0).any()):
        raise ValueError("dataset.l1_size_multiplier must be > 0 for all rows")

    out["crowding_extreme"] = _to_bool_flag(
        out["crowding_extreme"],
        "dataset.crowding_extreme",
    )

    if int(out.duplicated(subset=["timestamp"]).sum()) > 0:
        raise ValueError("Layer1 dataset has duplicate timestamp rows")

    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _derive_trade_id(position: pd.Series) -> pd.Series:
    pos = pd.to_numeric(position, errors="coerce").fillna(0.0)
    prev_pos = pos.shift(1).fillna(0.0)
    active = pos != 0.0

    start = active & ((prev_pos == 0.0) | (pos != prev_pos))
    trade_id = start.cumsum()
    trade_id = trade_id.where(active, np.nan)
    return trade_id.astype("Int64")


def _compute_trade_pnl(df: pd.DataFrame, pnl_col: str, position_col: str = "position") -> pd.Series:
    tmp = df[[pnl_col, position_col]].copy()
    tmp["_trade_id"] = _derive_trade_id(tmp[position_col])
    tmp = tmp.dropna(subset=["_trade_id"])
    if tmp.empty:
        return pd.Series(dtype=np.float64)

    tmp["_trade_id"] = tmp["_trade_id"].astype(int)
    return tmp.groupby("_trade_id")[pnl_col].sum().astype(np.float64)


def _max_drawdown_pct(equity: pd.Series) -> float:
    eq = pd.to_numeric(equity, errors="coerce").to_numpy(dtype=np.float64)
    if len(eq) == 0:
        return float("nan")

    run_max = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = (eq - run_max) / run_max

    finite = dd[np.isfinite(dd)]
    if len(finite) == 0:
        return float("nan")
    return float(abs(np.min(finite)) * 100.0)


def _risk_metric_from_equity(equity: pd.Series, periods_per_year: int) -> tuple[float, str]:
    ret = pd.to_numeric(equity, errors="coerce").pct_change()
    ret = ret.replace([np.inf, -np.inf], np.nan).dropna()

    if len(ret) > 1:
        std = float(ret.std(ddof=1))
        if np.isfinite(std) and std > 0:
            sharpe = float(ret.mean() / std * np.sqrt(periods_per_year))
            return sharpe, "sharpe"

    downside = ret[ret < 0]
    if len(downside) > 1:
        dstd = float(downside.std(ddof=1))
        if np.isfinite(dstd) and dstd > 0:
            sortino = float(ret.mean() / dstd * np.sqrt(periods_per_year))
            return sortino, "sortino"

    return float("nan"), "sharpe"


def _tail_losses(trade_pnl: pd.Series) -> tuple[float, float]:
    if trade_pnl.empty:
        return float("nan"), float("nan")

    losses = -trade_pnl[trade_pnl < 0]
    if losses.empty:
        return 0.0, 0.0

    return float(np.quantile(losses, 0.95)), float(np.quantile(losses, 0.99))


def _metric_bundle(
    df: pd.DataFrame,
    pnl_col: str,
    equity_col: str,
    position_col: str,
    periods_per_year: int,
) -> dict[str, Any]:
    trade_pnl = _compute_trade_pnl(df, pnl_col=pnl_col, position_col=position_col)
    n_trades = int(len(trade_pnl))

    expectancy = float(trade_pnl.mean()) if n_trades > 0 else float("nan")
    hit_rate = float((trade_pnl > 0).mean()) if n_trades > 0 else float("nan")

    net_pnl = float(pd.to_numeric(df[pnl_col], errors="coerce").fillna(0.0).sum())
    maxdd = _max_drawdown_pct(df[equity_col])
    sharpe_like, risk_used = _risk_metric_from_equity(df[equity_col], periods_per_year=periods_per_year)
    p95, p99 = _tail_losses(trade_pnl)

    return {
        "net_pnl": net_pnl,
        "expectancy_per_trade": expectancy,
        "hit_rate": hit_rate,
        "max_drawdown_pct": maxdd,
        "sharpe": sharpe_like,
        "n_trades": n_trades,
        "tail_loss_p95": p95,
        "tail_loss_p99": p99,
        "risk_metric_used": risk_used,
    }


def _delta_metrics(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    delta = {
        "net_pnl": float(cand["net_pnl"] - base["net_pnl"]),
        "expectancy_per_trade": float(cand["expectancy_per_trade"] - base["expectancy_per_trade"]),
        "hit_rate": float(cand["hit_rate"] - base["hit_rate"]),
        "max_drawdown_pct": float(cand["max_drawdown_pct"] - base["max_drawdown_pct"]),
        "sharpe": float(cand["sharpe"] - base["sharpe"]),
        "n_trades": int(cand["n_trades"] - base["n_trades"]),
    }

    base_n = int(base["n_trades"])
    cand_n = int(cand["n_trades"])
    if base_n <= 0:
        trade_drop_pct = 0.0 if cand_n <= 0 else float("inf")
    else:
        trade_drop_pct = max(0.0, float((base_n - cand_n) / base_n * 100.0))

    delta["trade_drop_pct"] = float(trade_drop_pct)
    return delta


def _split_stability(merged: pd.DataFrame, cfg: EvalConfig) -> list[dict[str, Any]]:
    idx_splits = np.array_split(np.arange(len(merged)), 3)
    rows: list[dict[str, Any]] = []

    for i, split_idx in enumerate(idx_splits, start=1):
        part = merged.iloc[split_idx].copy()

        base_m = _metric_bundle(
            part,
            pnl_col="pnl_bar",
            equity_col="equity",
            position_col="position",
            periods_per_year=cfg.periods_per_year,
        )
        cand_m = _metric_bundle(
            part,
            pnl_col="candidate_pnl_bar",
            equity_col="candidate_equity",
            position_col="position",
            periods_per_year=cfg.periods_per_year,
        )

        rows.append(
            {
                "split": f"OOS_{i}",
                "delta_expectancy": float(cand_m["expectancy_per_trade"] - base_m["expectancy_per_trade"]),
                "delta_maxdd": float(cand_m["max_drawdown_pct"] - base_m["max_drawdown_pct"]),
                "delta_hitrate": float(cand_m["hit_rate"] - base_m["hit_rate"]),
            }
        )

    return rows


def _split_stability_check(split_rows: list[dict[str, Any]]) -> tuple[bool, dict[str, int]]:
    valid_rows = []
    for row in split_rows:
        de = row["delta_expectancy"]
        dd = row["delta_maxdd"]
        dh = row["delta_hitrate"]
        if np.isfinite(de) and np.isfinite(dd) and np.isfinite(dh):
            valid_rows.append(row)

    improvement_count = sum(
        (r["delta_expectancy"] > 0)
        or (r["delta_maxdd"] < 0)
        or (r["delta_hitrate"] > 0)
        for r in valid_rows
    )

    no_joint_deterioration_count = sum(
        not ((r["delta_expectancy"] < 0) and (r["delta_maxdd"] > 0))
        for r in valid_rows
    )

    ok = (improvement_count >= 2) and (no_joint_deterioration_count >= 2)
    detail = {
        "valid_split_rows": int(len(valid_rows)),
        "improvement_count": int(improvement_count),
        "no_joint_deterioration_count": int(no_joint_deterioration_count),
    }
    return ok, detail


def _verdict(
    two_of_three_improved: bool,
    trade_drop_ok: bool,
    split_stability_ok: bool,
    trade_drop_pct: float,
    split_detail: dict[str, int],
) -> str:
    if two_of_three_improved and trade_drop_ok and split_stability_ok:
        return "PASS"

    near_trade_drop = np.isfinite(trade_drop_pct) and (35.0 < trade_drop_pct <= 40.0)
    near_split = split_detail.get("no_joint_deterioration_count", 0) >= 2
    if two_of_three_improved and near_trade_drop and near_split:
        return "BORDERLINE"

    return "FAIL"


def _next_action_from_status(status: str) -> str:
    if status == "PASS":
        return "Proceed to Layer 2 Basis"
    if status == "BORDERLINE":
        return "Retest Layer 1 once"
    return "Drop Layer 1"


def _build_metrics_csv(
    baseline_m: dict[str, Any],
    candidate_m: dict[str, Any],
    delta_m: dict[str, Any],
    split_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    scalar_metrics = [
        "net_pnl",
        "expectancy_per_trade",
        "hit_rate",
        "max_drawdown_pct",
        "sharpe",
        "n_trades",
        "tail_loss_p95",
        "tail_loss_p99",
    ]

    for m in scalar_metrics:
        rows.append({
            "section": "baseline",
            "metric": m,
            "value": baseline_m.get(m),
        })
        rows.append({
            "section": "candidate",
            "metric": m,
            "value": candidate_m.get(m),
        })

    for m in [
        "net_pnl",
        "expectancy_per_trade",
        "hit_rate",
        "max_drawdown_pct",
        "sharpe",
        "n_trades",
        "trade_drop_pct",
    ]:
        rows.append({
            "section": "delta",
            "metric": m,
            "value": delta_m.get(m),
        })

    for split in split_rows:
        split_name = split["split"]
        rows.append({
            "section": "split_stability",
            "metric": f"{split_name}.delta_expectancy",
            "value": split["delta_expectancy"],
        })
        rows.append({
            "section": "split_stability",
            "metric": f"{split_name}.delta_maxdd",
            "value": split["delta_maxdd"],
        })
        rows.append({
            "section": "split_stability",
            "metric": f"{split_name}.delta_hitrate",
            "value": split["delta_hitrate"],
        })

    return pd.DataFrame(rows)


def _build_summary_md(
    status: str,
    inputs: dict[str, str],
    baseline_m: dict[str, Any],
    candidate_m: dict[str, Any],
    delta_m: dict[str, Any],
    gate_checks: dict[str, Any],
    split_rows: list[dict[str, Any]],
    next_action: str,
    baseline_source_path: str,
    baseline_source_type: str,
    research_validity: bool,
) -> str:
    lines: list[str] = []

    lines.append("# Test 3 Layer 1 Evaluation Summary")
    lines.append("")

    if research_validity:
        lines.append("> **RESEARCH-VALID FINAL**")
    else:
        lines.append("> **NON-RESEARCH-VALID / BLOCKED**")
    lines.append("")

    lines.append(f"- Date (UTC): {_utc_now_iso()}")
    lines.append(f"- Status: **{status}**")
    lines.append(f"- Next action: **{next_action}**")
    lines.append(f"- baseline_source_path: {baseline_source_path}")
    lines.append(f"- baseline_source_type: {baseline_source_type}")
    lines.append(f"- research_validity: {str(research_validity).lower()}")
    lines.append("")

    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Baseline CSV: {inputs['baseline_csv']}")
    lines.append(f"- Baseline meta: {inputs['baseline_meta']}")
    lines.append(f"- Layer1 dataset: {inputs['dataset_csv']}")
    lines.append(f"- Ablation CSV: {inputs['ablation_csv']}")
    lines.append("")

    lines.append("## Core Metrics")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta |")
    lines.append("|---|---:|---:|---:|")

    for metric in [
        "net_pnl",
        "expectancy_per_trade",
        "hit_rate",
        "max_drawdown_pct",
        "sharpe",
        "n_trades",
        "tail_loss_p95",
        "tail_loss_p99",
    ]:
        b = baseline_m.get(metric)
        c = candidate_m.get(metric)
        d = delta_m.get(metric, np.nan)

        if metric == "n_trades":
            lines.append(f"| {metric} | {int(b)} | {int(c)} | {int(d)} |")
        else:
            lines.append(f"| {metric} | {float(b):.8f} | {float(c):.8f} | {float(d):.8f} |")

    lines.append(
        f"| trade_drop_pct | - | - | {float(delta_m.get('trade_drop_pct', np.nan)):.4f}% |"
    )
    lines.append("")

    lines.append("## Gate Checks")
    lines.append("")
    lines.append(
        f"- two_of_three_improved: **{gate_checks['two_of_three_improved']}**"
    )
    lines.append(f"- trade_drop_ok: **{gate_checks['trade_drop_ok']}**")
    lines.append(f"- split_stability_ok: **{gate_checks['split_stability_ok']}**")
    lines.append("")

    lines.append("## Split Stability")
    lines.append("")
    lines.append("| Split | delta_expectancy | delta_maxdd | delta_hitrate |")
    lines.append("|---|---:|---:|---:|")
    for row in split_rows:
        lines.append(
            "| {split} | {de:.8f} | {dd:.8f} | {dh:.8f} |".format(
                split=row["split"],
                de=float(row["delta_expectancy"]),
                dd=float(row["delta_maxdd"]),
                dh=float(row["delta_hitrate"]),
            )
        )

    lines.append("")
    lines.append(
        "Risk metric note: `sharpe` field uses Sortino only when Sharpe is unavailable (zero/invalid stdev)."
    )

    return "\n".join(lines)


def run_test3_layer1_eval(
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    baseline_meta: Path | None = DEFAULT_BASELINE_META,
    dataset_csv: Path = DEFAULT_DATASET_CSV,
    ablation_csv: Path = DEFAULT_ABLATION_CSV,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_json: Path = DEFAULT_OUT_JSON,
    out_metrics: Path = DEFAULT_OUT_METRICS,
    out_summary: Path = DEFAULT_OUT_SUMMARY,
    baseline_source_type: str = "auto",
) -> dict[str, Any]:
    _setup_logging()

    cfg = _load_config(config_path)
    resolved_source_type = _resolve_baseline_source_type(
        path=baseline_csv,
        source_type=baseline_source_type,
    )
    research_validity = resolved_source_type == "external"

    _require_files([dataset_csv])

    dataset_raw = pd.read_csv(dataset_csv)
    dataset_df = _normalize_dataset_df(dataset_raw, cfg)

    external_contract_report: dict[str, Any] | None = None
    if resolved_source_type == "external":
        baseline_df, contract_report = validate_external_baseline_csv(baseline_csv)
        external_contract_report = contract_report.to_dict()
        if not contract_report.ok:
            reason = (
                "External baseline source is missing or invalid. "
                "Final Layer 1 evaluation is blocked until a valid external baseline file is provided."
            )
            return _write_blocked_external_artifacts(
                baseline_csv=baseline_csv,
                out_json=out_json,
                out_metrics=out_metrics,
                out_summary=out_summary,
                dataset_csv=dataset_csv,
                ablation_csv=ablation_csv,
                reason=reason,
                missing_or_invalid_fields=contract_report.missing_or_invalid_fields,
                external_contract_report=external_contract_report,
            )
        assert baseline_df is not None
    else:
        _require_files([baseline_csv])
        baseline_raw = pd.read_csv(baseline_csv)
        baseline_df = _normalize_baseline_df(baseline_raw, cfg)

    layer_cols = ["timestamp", "l1_size_multiplier", "crowding_extreme"]
    joined = pd.merge(
        baseline_df,
        dataset_df[layer_cols],
        on="timestamp",
        how="inner",
        validate="one_to_one",
    ).sort_values("timestamp").reset_index(drop=True)

    if joined.empty:
        raise ValueError("Join by timestamp produced zero rows")

    if len(joined) != len(baseline_df):
        missing = int(len(baseline_df) - len(joined))
        raise ValueError(
            "Timestamp join is not exact for 15m bars; "
            f"{missing} baseline rows do not have Layer1 match"
        )

    baseline_size = joined["baseline_size"].to_numpy(dtype=np.float64)
    l1_mult = joined["l1_size_multiplier"].to_numpy(dtype=np.float64)
    pnl_bar = joined["pnl_bar"].to_numpy(dtype=np.float64)

    candidate_size = baseline_size * l1_mult

    ratio = np.zeros_like(candidate_size, dtype=np.float64)
    active_mask = baseline_size != 0.0
    ratio[active_mask] = candidate_size[active_mask] / baseline_size[active_mask]

    candidate_pnl_bar = np.zeros_like(pnl_bar, dtype=np.float64)
    candidate_pnl_bar[active_mask] = pnl_bar[active_mask] * ratio[active_mask]
    candidate_pnl_bar[~active_mask] = 0.0

    if not bool(np.all(np.isfinite(candidate_pnl_bar))):
        raise ValueError("candidate_pnl_bar contains inf/NaN after size scaling")

    if cfg.equity_start is None:
        equity_start = float(joined["equity"].iloc[0] - joined["pnl_bar"].iloc[0])
    else:
        equity_start = float(cfg.equity_start)

    candidate_equity = equity_start + np.cumsum(candidate_pnl_bar)

    if not bool(np.all(np.isfinite(candidate_equity))):
        raise ValueError("candidate_equity contains inf/NaN")

    joined["candidate_size"] = candidate_size
    joined["candidate_pnl_bar"] = candidate_pnl_bar
    joined["candidate_equity"] = candidate_equity

    baseline_metrics = _metric_bundle(
        joined,
        pnl_col="pnl_bar",
        equity_col="equity",
        position_col="position",
        periods_per_year=cfg.periods_per_year,
    )
    candidate_metrics = _metric_bundle(
        joined,
        pnl_col="candidate_pnl_bar",
        equity_col="candidate_equity",
        position_col="position",
        periods_per_year=cfg.periods_per_year,
    )
    delta = _delta_metrics(baseline_metrics, candidate_metrics)

    split_rows = _split_stability(joined, cfg)

    expectancy_up = bool(delta["expectancy_per_trade"] > 0)
    maxdd_down = bool(delta["max_drawdown_pct"] < 0)
    hitrate_up = bool(delta["hit_rate"] > 0)
    two_of_three_improved = int(expectancy_up) + int(maxdd_down) + int(hitrate_up) >= 2

    trade_drop_ok = bool(delta["trade_drop_pct"] <= 35.0)
    split_stability_ok, split_detail = _split_stability_check(split_rows)

    status = _verdict(
        two_of_three_improved=two_of_three_improved,
        trade_drop_ok=trade_drop_ok,
        split_stability_ok=split_stability_ok,
        trade_drop_pct=float(delta["trade_drop_pct"]),
        split_detail=split_detail,
    )
    next_action = _next_action_from_status(status)

    if not research_validity:
        next_action = (
            "NON-RESEARCH-VALID run. Import a valid external baseline artifact and rerun to obtain "
            "RESEARCH-VALID FINAL status."
        )

    inputs = {
        "baseline_csv": _to_display_path(baseline_csv),
        "baseline_meta": _to_display_path(baseline_meta) if baseline_meta is not None else "N/A",
        "dataset_csv": _to_display_path(dataset_csv),
        "ablation_csv": _to_display_path(ablation_csv),
    }

    baseline_source_path = _to_display_path(baseline_csv)

    out = {
        "test": "Test 3 Layer 1 Evaluation",
        "date_run_utc": _utc_now_iso(),
        "status": status,
        "baseline_source_path": baseline_source_path,
        "baseline_source_type": resolved_source_type,
        "research_validity": bool(research_validity),
        "inputs": {
            "baseline_csv": inputs["baseline_csv"],
            "baseline_meta": inputs["baseline_meta"],
            "dataset_csv": inputs["dataset_csv"],
        },
        "provenance": {
            "baseline_source_path": baseline_source_path,
            "baseline_source_type": resolved_source_type,
            "research_validity": bool(research_validity),
            "external_contract_report": external_contract_report,
        },
        "metrics": {
            "baseline": {
                "net_pnl": float(baseline_metrics["net_pnl"]),
                "expectancy_per_trade": float(baseline_metrics["expectancy_per_trade"]),
                "hit_rate": float(baseline_metrics["hit_rate"]),
                "max_drawdown_pct": float(baseline_metrics["max_drawdown_pct"]),
                "sharpe": float(baseline_metrics["sharpe"]),
                "n_trades": int(baseline_metrics["n_trades"]),
                "tail_loss_p95": float(baseline_metrics["tail_loss_p95"]),
                "tail_loss_p99": float(baseline_metrics["tail_loss_p99"]),
            },
            "candidate": {
                "net_pnl": float(candidate_metrics["net_pnl"]),
                "expectancy_per_trade": float(candidate_metrics["expectancy_per_trade"]),
                "hit_rate": float(candidate_metrics["hit_rate"]),
                "max_drawdown_pct": float(candidate_metrics["max_drawdown_pct"]),
                "sharpe": float(candidate_metrics["sharpe"]),
                "n_trades": int(candidate_metrics["n_trades"]),
                "tail_loss_p95": float(candidate_metrics["tail_loss_p95"]),
                "tail_loss_p99": float(candidate_metrics["tail_loss_p99"]),
            },
            "delta": {
                "net_pnl": float(delta["net_pnl"]),
                "expectancy_per_trade": float(delta["expectancy_per_trade"]),
                "hit_rate": float(delta["hit_rate"]),
                "max_drawdown_pct": float(delta["max_drawdown_pct"]),
                "sharpe": float(delta["sharpe"]),
                "n_trades": int(delta["n_trades"]),
                "trade_drop_pct": float(delta["trade_drop_pct"]),
            },
        },
        "split_stability": split_rows,
        "gate_checks": {
            "two_of_three_improved": bool(two_of_three_improved),
            "trade_drop_ok": bool(trade_drop_ok),
            "split_stability_ok": bool(split_stability_ok),
        },
        "next_action": next_action,
    }

    metrics_df = _build_metrics_csv(
        baseline_m=baseline_metrics,
        candidate_m=candidate_metrics,
        delta_m=delta,
        split_rows=split_rows,
    )

    summary_md = _build_summary_md(
        status=status,
        inputs=inputs,
        baseline_m=baseline_metrics,
        candidate_m=candidate_metrics,
        delta_m=delta,
        gate_checks=out["gate_checks"],
        split_rows=split_rows,
        next_action=next_action,
        baseline_source_path=baseline_source_path,
        baseline_source_type=resolved_source_type,
        research_validity=research_validity,
    )

    _write_json(out_json, out)

    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_metrics, index=False)

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(summary_md, encoding="utf-8")

    LOGGER.info("Wrote JSON: %s", out_json)
    LOGGER.info("Wrote metrics CSV: %s", out_metrics)
    LOGGER.info("Wrote summary MD: %s", out_summary)

    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Test 3 Layer 1 dedicated evaluation runner")
    parser.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    parser.add_argument("--baseline-meta", default="")
    parser.add_argument(
        "--baseline-source-type",
        default="auto",
        choices=["auto", "external", "synthetic"],
        help="Set baseline provenance type. auto infers external only for inputs/external_baseline/*",
    )
    parser.add_argument("--dataset-csv", default=str(DEFAULT_DATASET_CSV))
    parser.add_argument("--ablation-csv", default=str(DEFAULT_ABLATION_CSV))
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-metrics", "--out-csv", dest="out_metrics", default=str(DEFAULT_OUT_METRICS))
    parser.add_argument("--out-summary", "--out-md", dest="out_summary", default=str(DEFAULT_OUT_SUMMARY))
    return parser


def main() -> None:
    _setup_logging()
    args = _build_arg_parser().parse_args()

    try:
        baseline_meta = Path(args.baseline_meta) if args.baseline_meta else None
        result = run_test3_layer1_eval(
            baseline_csv=Path(args.baseline_csv),
            baseline_meta=baseline_meta,
            dataset_csv=Path(args.dataset_csv),
            ablation_csv=Path(args.ablation_csv),
            config_path=Path(args.config_path),
            out_json=Path(args.out_json),
            out_metrics=Path(args.out_metrics),
            out_summary=Path(args.out_summary),
            baseline_source_type=args.baseline_source_type,
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Layer 1 evaluation failed fast: %s", exc)
        raise SystemExit(1) from exc

    print("=== TEST 3 LAYER 1 EVALUATION ===")
    print(f"Status:      {result['status']}")
    print(f"Next action: {result['next_action']}")
    print(f"Source type: {result['baseline_source_type']}")
    print(f"Research-validity: {result['research_validity']}")
    print(f"JSON:        {_to_display_path(Path(args.out_json))}")
    print(f"Metrics CSV: {_to_display_path(Path(args.out_metrics))}")
    print(f"Summary MD:  {_to_display_path(Path(args.out_summary))}")
    print("=================================")

    if result["status"] == "BLOCKED_EXTERNAL_BASELINE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
