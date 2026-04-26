from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test3_layers.baseline_contract import validate_external_baseline_csv
from tests.test3_layers.layer2_lock import (  # noqa: E402
    DEFAULT_LOCK_CSV as DEFAULT_LAYER2_LOCK_CSV,
)
from tests.test3_layers.layer2_lock import (  # noqa: E402
    DEFAULT_LOCK_META as DEFAULT_LAYER2_LOCK_META,
)
from tests.test3_layers.layer2_lock import validate_layer2_lock  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_BASELINE_CSV = (
    PROJECT_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"
)
DEFAULT_LAYER2_EVAL_JSON = PROJECT_ROOT / "results" / "test3_layer2_eval_true.json"
DEFAULT_LAYER3_READINESS_JSON = PROJECT_ROOT / "results" / "test3_layer3_readiness.json"
DEFAULT_LAYER3_DATASET_CSV = PROJECT_ROOT / "results" / "test3_layer3_dataset.csv"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "test3_layer3_eval_config.json"

DEFAULT_OUT_JSON = PROJECT_ROOT / "results" / "test3_layer3_eval_true.json"
DEFAULT_OUT_METRICS = PROJECT_ROOT / "results" / "test3_layer3_eval_true_metrics.csv"
DEFAULT_OUT_SUMMARY = PROJECT_ROOT / "results" / "test3_layer3_eval_true_summary.md"

REQUIRED_DATASET_COLS = [
    "timestamp",
    "l1_size_multiplier",
    "l2_size_multiplier",
    "l3_size_multiplier",
]


@dataclass
class EvalConfig:
    periods_per_year: int = 365 * 24 * 4
    equity_start: float | None = None
    trade_drop_threshold_pct: float = 35.0
    borderline_trade_drop_threshold_pct: float = 40.0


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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be object: {path}")
    return payload


def _load_config(path: Path) -> EvalConfig:
    cfg = EvalConfig()
    if not path.exists():
        LOGGER.info("Layer3 eval config not found, using defaults: %s", path)
        return cfg

    raw = _load_json(path)

    if "periods_per_year" in raw:
        cfg.periods_per_year = int(raw["periods_per_year"])
    if "equity_start" in raw:
        val = raw["equity_start"]
        cfg.equity_start = None if val is None else float(val)
    if "trade_drop_threshold_pct" in raw:
        cfg.trade_drop_threshold_pct = float(raw["trade_drop_threshold_pct"])
    if "borderline_trade_drop_threshold_pct" in raw:
        cfg.borderline_trade_drop_threshold_pct = float(raw["borderline_trade_drop_threshold_pct"])

    return cfg


def _to_bool_flag(series: pd.Series, col_name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        bad = int(numeric.isna().sum())
        raise ValueError(f"Column '{col_name}' cannot be parsed as bool/int flag ({bad} invalid rows)")
    return (numeric != 0).astype(bool)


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


def _normalize_layer3_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_DATASET_COLS if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Layer3 dataset missing required columns: {missing}")

    out = pd.DataFrame(index=raw_df.index)
    out["timestamp"] = _coerce_utc_timestamp(raw_df["timestamp"], "dataset.timestamp")

    out["l1_size_multiplier"] = _coerce_finite_numeric(
        raw_df["l1_size_multiplier"],
        "dataset.l1_size_multiplier",
    )
    out["l2_size_multiplier"] = _coerce_finite_numeric(
        raw_df["l2_size_multiplier"],
        "dataset.l2_size_multiplier",
    )
    out["l3_size_multiplier"] = _coerce_finite_numeric(
        raw_df["l3_size_multiplier"],
        "dataset.l3_size_multiplier",
    )

    if bool((out["l1_size_multiplier"] <= 0).any()):
        raise ValueError("dataset.l1_size_multiplier must be > 0 for all rows")
    if bool((out["l2_size_multiplier"] <= 0).any()):
        raise ValueError("dataset.l2_size_multiplier must be > 0 for all rows")
    if bool((out["l3_size_multiplier"] <= 0).any()):
        raise ValueError("dataset.l3_size_multiplier must be > 0 for all rows")

    if "l3_toxic_extreme" in raw_df.columns:
        out["l3_toxic_extreme"] = _to_bool_flag(
            raw_df["l3_toxic_extreme"],
            "dataset.l3_toxic_extreme",
        )
    else:
        out["l3_toxic_extreme"] = out["l3_size_multiplier"] <= 0.5

    if int(out.duplicated(subset=["timestamp"]).sum()) > 0:
        raise ValueError("Layer3 dataset has duplicate timestamp rows")

    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def _evaluate_layer2_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "pass": False,
            "reason": f"Layer2 eval JSON not found: {path}",
            "status": "MISSING_FILE",
            "research_validity": None,
        }

    try:
        payload = _load_json(path)
    except Exception as exc:  # noqa: BLE001
        return {
            "pass": False,
            "reason": f"Unable to parse Layer2 eval JSON: {exc}",
            "status": "INVALID_JSON",
            "research_validity": None,
        }

    status = str(payload.get("status", "UNKNOWN"))
    rv = payload.get("research_validity")

    if status != "PASS":
        return {
            "pass": False,
            "reason": f"Layer2 status must be PASS (actual={status})",
            "status": status,
            "research_validity": rv,
        }

    if rv is not True:
        return {
            "pass": False,
            "reason": "Layer2 research_validity must be true",
            "status": status,
            "research_validity": rv,
        }

    return {
        "pass": True,
        "reason": "Layer2 PASS gate satisfied",
        "status": status,
        "research_validity": rv,
        "next_action": payload.get("next_action"),
    }


def _evaluate_layer3_readiness_gate(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "pass": False,
            "reason": f"Layer3 readiness JSON not found: {path}",
            "status": "MISSING_FILE",
        }

    try:
        payload = _load_json(path)
    except Exception as exc:  # noqa: BLE001
        return {
            "pass": False,
            "reason": f"Unable to parse Layer3 readiness JSON: {exc}",
            "status": "INVALID_JSON",
        }

    status = str(payload.get("status", "UNKNOWN"))
    if status != "READY_FOR_LAYER3_EVAL":
        return {
            "pass": False,
            "reason": f"Layer3 readiness status must be READY_FOR_LAYER3_EVAL (actual={status})",
            "status": status,
            "next_action": payload.get("next_action"),
        }

    return {
        "pass": True,
        "reason": "Layer3 readiness gate satisfied",
        "status": status,
        "next_action": payload.get("next_action"),
    }


def _build_blocked_summary_md(
    status: str,
    reason: str,
    next_action: str,
    details: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Test 3 Layer 3 Evaluation Summary")
    lines.append("")
    lines.append("> **NON-RESEARCH-VALID / BLOCKED**")
    lines.append("")
    lines.append(f"- Date (UTC): {_utc_now_iso()}")
    lines.append(f"- Status: **{status}**")
    lines.append(f"- Reason: {reason}")
    lines.append("- research_validity: false")
    lines.append("")
    lines.append("## Details")
    lines.append("")
    for key, value in details.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Next Action")
    lines.append("")
    lines.append(f"- {next_action}")
    return "\n".join(lines)


def _write_blocked_artifacts(
    status: str,
    reason: str,
    next_action: str,
    out_json: Path,
    out_metrics: Path,
    out_summary: Path,
    details: dict[str, Any],
) -> dict[str, Any]:
    out = {
        "test": "Test 3 Layer 3 Evaluation",
        "date_run_utc": _utc_now_iso(),
        "status": status,
        "reason": reason,
        "next_action": next_action,
        "research_validity": False,
        "details": details,
    }

    _write_json(out_json, out)

    metrics_df = pd.DataFrame(
        [
            {"section": "status", "metric": "status", "value": status},
            {"section": "status", "metric": "research_validity", "value": False},
            {"section": "status", "metric": "reason", "value": reason},
        ]
    )
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_metrics, index=False)

    summary_md = _build_blocked_summary_md(
        status=status,
        reason=reason,
        next_action=next_action,
        details=details,
    )
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(summary_md, encoding="utf-8")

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
            pnl_col="layer2_pnl_bar",
            equity_col="layer2_equity",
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
    valid_rows: list[dict[str, Any]] = []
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
    cfg: EvalConfig,
) -> str:
    if two_of_three_improved and trade_drop_ok and split_stability_ok:
        return "PASS"

    near_trade_drop = np.isfinite(trade_drop_pct) and (
        cfg.trade_drop_threshold_pct < trade_drop_pct <= cfg.borderline_trade_drop_threshold_pct
    )
    near_split = split_detail.get("no_joint_deterioration_count", 0) >= 2
    if two_of_three_improved and near_trade_drop and near_split:
        return "BORDERLINE"

    return "FAIL"


def _next_action_from_status(status: str) -> str:
    if status == "PASS":
        return "Layer stack ready for strategy integration"
    if status == "BORDERLINE":
        return "Retest Layer 3 once"
    return "Drop Layer 3"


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
        rows.append({"section": "baseline_layer2", "metric": m, "value": baseline_m.get(m)})
        rows.append({"section": "candidate_layer3", "metric": m, "value": candidate_m.get(m)})

    for m in [
        "net_pnl",
        "expectancy_per_trade",
        "hit_rate",
        "max_drawdown_pct",
        "sharpe",
        "n_trades",
        "trade_drop_pct",
    ]:
        rows.append({"section": "delta", "metric": m, "value": delta_m.get(m)})

    for split in split_rows:
        split_name = split["split"]
        rows.append(
            {
                "section": "split_stability",
                "metric": f"{split_name}.delta_expectancy",
                "value": split["delta_expectancy"],
            }
        )
        rows.append(
            {
                "section": "split_stability",
                "metric": f"{split_name}.delta_maxdd",
                "value": split["delta_maxdd"],
            }
        )
        rows.append(
            {
                "section": "split_stability",
                "metric": f"{split_name}.delta_hitrate",
                "value": split["delta_hitrate"],
            }
        )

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
) -> str:
    lines: list[str] = []

    lines.append("# Test 3 Layer 3 Evaluation Summary")
    lines.append("")
    lines.append("> **RESEARCH-VALID FINAL**")
    lines.append("")

    lines.append(f"- Date (UTC): {_utc_now_iso()}")
    lines.append(f"- Status: **{status}**")
    lines.append(f"- Next action: **{next_action}**")
    lines.append("- research_validity: true")
    lines.append("- composition: multiplicative (Layer1 x Layer2 x Layer3)")
    lines.append("")

    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Baseline CSV: {inputs['baseline_csv']}")
    lines.append(f"- Layer2 eval JSON: {inputs['layer2_eval_json']}")
    lines.append(f"- Layer3 readiness JSON: {inputs['layer3_readiness_json']}")
    lines.append(f"- Layer3 dataset CSV: {inputs['layer3_dataset_csv']}")
    lines.append("")

    lines.append("## Core Metrics")
    lines.append("")
    lines.append("| Metric | Baseline (Layer1 x Layer2) | Candidate (Layer1 x Layer2 x Layer3) | Delta |")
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
    lines.append(f"- two_of_three_improved: **{gate_checks['two_of_three_improved']}**")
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
        "Risk metric note: sharpe field uses Sortino only when Sharpe is unavailable (zero/invalid stdev)."
    )

    return "\n".join(lines)


def run_test3_layer3_eval(
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    layer2_lock_csv: Path = DEFAULT_LAYER2_LOCK_CSV,
    layer2_lock_meta: Path = DEFAULT_LAYER2_LOCK_META,
    layer2_eval_json: Path = DEFAULT_LAYER2_EVAL_JSON,
    layer3_readiness_json: Path = DEFAULT_LAYER3_READINESS_JSON,
    layer3_dataset_csv: Path = DEFAULT_LAYER3_DATASET_CSV,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_json: Path = DEFAULT_OUT_JSON,
    out_metrics: Path = DEFAULT_OUT_METRICS,
    out_summary: Path = DEFAULT_OUT_SUMMARY,
) -> dict[str, Any]:
    _setup_logging()

    cfg = _load_config(config_path)

    layer2_lock_report = validate_layer2_lock(
        lock_csv_path=layer2_lock_csv,
        lock_meta_path=layer2_lock_meta,
    )
    if not layer2_lock_report.get("valid", False):
        return _write_blocked_artifacts(
            status="BLOCKED_LAYER2_LOCK",
            reason="Layer2 lock is invalid or missing.",
            next_action="Fix Layer2 lock artifacts and rerun Layer3 eval.",
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "layer2_lock_csv": _to_display_path(layer2_lock_csv),
                "layer2_lock_meta": _to_display_path(layer2_lock_meta),
            },
        )

    layer2_gate = _evaluate_layer2_gate(layer2_eval_json)
    if not layer2_gate["pass"]:
        return _write_blocked_artifacts(
            status="BLOCKED_LAYER2_GATE",
            reason=str(layer2_gate["reason"]),
            next_action="Run/fix Layer2 evaluation to PASS with research_validity=true, then rerun Layer3 eval.",
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "layer2_eval_json": _to_display_path(layer2_eval_json),
                "layer2_status": layer2_gate.get("status"),
                "layer2_research_validity": layer2_gate.get("research_validity"),
            },
        )

    layer3_gate = _evaluate_layer3_readiness_gate(layer3_readiness_json)
    if not layer3_gate["pass"]:
        return _write_blocked_artifacts(
            status="BLOCKED_LAYER3_READINESS",
            reason=str(layer3_gate["reason"]),
            next_action="Run/fix Layer3 readiness until status READY_FOR_LAYER3_EVAL, then rerun Layer3 eval.",
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "layer3_readiness_json": _to_display_path(layer3_readiness_json),
                "layer3_readiness_status": layer3_gate.get("status"),
                "layer3_readiness_next_action": layer3_gate.get("next_action"),
            },
        )

    if not layer3_dataset_csv.exists():
        return _write_blocked_artifacts(
            status="BLOCKED_INPUT_DATA",
            reason="Layer3 dataset CSV not found.",
            next_action="Generate Layer3 dataset via readiness runner, then rerun Layer3 eval.",
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "layer3_dataset_csv": _to_display_path(layer3_dataset_csv),
            },
        )

    try:
        dataset_raw = pd.read_csv(layer3_dataset_csv)
        dataset_df = _normalize_layer3_dataset(dataset_raw)
    except Exception as exc:  # noqa: BLE001
        return _write_blocked_artifacts(
            status="BLOCKED_INPUT_DATA",
            reason=f"Layer3 dataset normalization failed: {exc}",
            next_action="Fix Layer3 dataset schema/data and rerun Layer3 eval.",
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "layer3_dataset_csv": _to_display_path(layer3_dataset_csv),
            },
        )

    baseline_df, contract_report = validate_external_baseline_csv(baseline_csv)
    if not contract_report.ok or baseline_df is None:
        return _write_blocked_artifacts(
            status="BLOCKED_EXTERNAL_BASELINE",
            reason=(
                "External baseline source is missing or invalid. "
                "Layer3 evaluation is blocked until a valid external baseline file is provided."
            ),
            next_action=(
                "Provide valid external baseline CSV at "
                f"{_to_display_path(baseline_csv)} with required canonical fields, then rerun Layer3 eval."
            ),
            out_json=out_json,
            out_metrics=out_metrics,
            out_summary=out_summary,
            details={
                "baseline_csv": _to_display_path(baseline_csv),
                "missing_or_invalid_fields": contract_report.missing_or_invalid_fields,
            },
        )

    join_cols = [
        "timestamp",
        "l1_size_multiplier",
        "l2_size_multiplier",
        "l3_size_multiplier",
        "l3_toxic_extreme",
    ]
    joined = pd.merge(
        baseline_df,
        dataset_df[join_cols],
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
            f"{missing} baseline rows do not have Layer3 match"
        )

    baseline_size = joined["baseline_size"].to_numpy(dtype=np.float64)
    l1_mult = joined["l1_size_multiplier"].to_numpy(dtype=np.float64)
    l2_mult = joined["l2_size_multiplier"].to_numpy(dtype=np.float64)
    l3_mult = joined["l3_size_multiplier"].to_numpy(dtype=np.float64)
    pnl_bar = joined["pnl_bar"].to_numpy(dtype=np.float64)

    layer2_size = baseline_size * l1_mult * l2_mult
    candidate_size = layer2_size * l3_mult

    layer2_ratio = np.zeros_like(layer2_size, dtype=np.float64)
    candidate_ratio = np.zeros_like(candidate_size, dtype=np.float64)
    active_mask = baseline_size != 0.0

    layer2_ratio[active_mask] = layer2_size[active_mask] / baseline_size[active_mask]
    candidate_ratio[active_mask] = candidate_size[active_mask] / baseline_size[active_mask]

    layer2_pnl_bar = np.zeros_like(pnl_bar, dtype=np.float64)
    candidate_pnl_bar = np.zeros_like(pnl_bar, dtype=np.float64)

    layer2_pnl_bar[active_mask] = pnl_bar[active_mask] * layer2_ratio[active_mask]
    candidate_pnl_bar[active_mask] = pnl_bar[active_mask] * candidate_ratio[active_mask]

    if not bool(np.all(np.isfinite(layer2_pnl_bar))):
        raise ValueError("layer2_pnl_bar contains inf/NaN after size scaling")
    if not bool(np.all(np.isfinite(candidate_pnl_bar))):
        raise ValueError("candidate_pnl_bar contains inf/NaN after size scaling")

    if cfg.equity_start is None:
        equity_start = float(joined["equity"].iloc[0] - joined["pnl_bar"].iloc[0])
    else:
        equity_start = float(cfg.equity_start)

    layer2_equity = equity_start + np.cumsum(layer2_pnl_bar)
    candidate_equity = equity_start + np.cumsum(candidate_pnl_bar)

    if not bool(np.all(np.isfinite(layer2_equity))):
        raise ValueError("layer2_equity contains inf/NaN")
    if not bool(np.all(np.isfinite(candidate_equity))):
        raise ValueError("candidate_equity contains inf/NaN")

    joined["layer2_size"] = layer2_size
    joined["candidate_size"] = candidate_size
    joined["layer2_pnl_bar"] = layer2_pnl_bar
    joined["candidate_pnl_bar"] = candidate_pnl_bar
    joined["layer2_equity"] = layer2_equity
    joined["candidate_equity"] = candidate_equity

    baseline_metrics = _metric_bundle(
        joined,
        pnl_col="layer2_pnl_bar",
        equity_col="layer2_equity",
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

    trade_drop_ok = bool(delta["trade_drop_pct"] <= cfg.trade_drop_threshold_pct)
    split_stability_ok, split_detail = _split_stability_check(split_rows)

    status = _verdict(
        two_of_three_improved=two_of_three_improved,
        trade_drop_ok=trade_drop_ok,
        split_stability_ok=split_stability_ok,
        trade_drop_pct=float(delta["trade_drop_pct"]),
        split_detail=split_detail,
        cfg=cfg,
    )
    next_action = _next_action_from_status(status)

    inputs = {
        "baseline_csv": _to_display_path(baseline_csv),
        "layer2_eval_json": _to_display_path(layer2_eval_json),
        "layer3_readiness_json": _to_display_path(layer3_readiness_json),
        "layer3_dataset_csv": _to_display_path(layer3_dataset_csv),
    }

    out = {
        "test": "Test 3 Layer 3 Evaluation",
        "date_run_utc": _utc_now_iso(),
        "status": status,
        "research_validity": True,
        "inputs": inputs,
        "provenance": {
            "baseline_source_path": _to_display_path(baseline_csv),
            "baseline_source_type": "external",
            "research_validity": True,
            "external_contract_report": contract_report.to_dict(),
            "layer2_lock_report": layer2_lock_report,
            "layer2_gate_report": layer2_gate,
            "layer3_readiness_gate_report": layer3_gate,
        },
        "composition": "multiplicative",
        "metrics": {
            "baseline_layer1_x_layer2": {
                "net_pnl": float(baseline_metrics["net_pnl"]),
                "expectancy_per_trade": float(baseline_metrics["expectancy_per_trade"]),
                "hit_rate": float(baseline_metrics["hit_rate"]),
                "max_drawdown_pct": float(baseline_metrics["max_drawdown_pct"]),
                "sharpe": float(baseline_metrics["sharpe"]),
                "n_trades": int(baseline_metrics["n_trades"]),
                "tail_loss_p95": float(baseline_metrics["tail_loss_p95"]),
                "tail_loss_p99": float(baseline_metrics["tail_loss_p99"]),
            },
            "candidate_layer1_x_layer2_x_layer3": {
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
            "trade_drop_threshold_pct": float(cfg.trade_drop_threshold_pct),
            "borderline_trade_drop_threshold_pct": float(cfg.borderline_trade_drop_threshold_pct),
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
    parser = argparse.ArgumentParser(description="Run Test 3 Layer 3 dedicated evaluation runner")
    parser.add_argument("--baseline-csv", default=str(DEFAULT_BASELINE_CSV))
    parser.add_argument("--layer2-lock-csv", default=str(DEFAULT_LAYER2_LOCK_CSV))
    parser.add_argument("--layer2-lock-meta", default=str(DEFAULT_LAYER2_LOCK_META))
    parser.add_argument("--layer2-eval-json", default=str(DEFAULT_LAYER2_EVAL_JSON))
    parser.add_argument("--layer3-readiness-json", default=str(DEFAULT_LAYER3_READINESS_JSON))
    parser.add_argument("--layer3-dataset-csv", default=str(DEFAULT_LAYER3_DATASET_CSV))
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-metrics", "--out-csv", dest="out_metrics", default=str(DEFAULT_OUT_METRICS))
    parser.add_argument("--out-summary", "--out-md", dest="out_summary", default=str(DEFAULT_OUT_SUMMARY))
    return parser


def main() -> None:
    _setup_logging()
    args = _build_arg_parser().parse_args()

    try:
        result = run_test3_layer3_eval(
            baseline_csv=Path(args.baseline_csv),
            layer2_lock_csv=Path(args.layer2_lock_csv),
            layer2_lock_meta=Path(args.layer2_lock_meta),
            layer2_eval_json=Path(args.layer2_eval_json),
            layer3_readiness_json=Path(args.layer3_readiness_json),
            layer3_dataset_csv=Path(args.layer3_dataset_csv),
            config_path=Path(args.config_path),
            out_json=Path(args.out_json),
            out_metrics=Path(args.out_metrics),
            out_summary=Path(args.out_summary),
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Layer 3 evaluation failed fast: %s", exc)
        raise SystemExit(1) from exc

    print("=== TEST 3 LAYER 3 EVALUATION ===")
    print(f"Status:      {result['status']}")
    print(f"Next action: {result['next_action']}")
    print(f"Research-validity: {result['research_validity']}")
    print(f"JSON:        {_to_display_path(Path(args.out_json))}")
    print(f"Metrics CSV: {_to_display_path(Path(args.out_metrics))}")
    print(f"Summary MD:  {_to_display_path(Path(args.out_summary))}")
    print("=================================")

    if result["status"].startswith("BLOCKED"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
