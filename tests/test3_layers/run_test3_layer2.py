from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test3_layers.data_ingest import (  # noqa: E402
    ensure_ingest_directories,
    load_latest_spot_klines_csv,
    load_spot_klines_csv,
)
from tests.test3_layers.layer1_funding_oi import load_klines_csv  # noqa: E402
from tests.test3_layers.layer2_basis import (  # noqa: E402
    Layer2Config,
    build_layer2_dataset,
    evaluate_quality_gates,
    run_ablation_framework,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_LAYER1_EVAL_JSON = PROJECT_ROOT / "results" / "test3_layer1_eval_true.json"
DEFAULT_LAYER1_DATASET_CSV = PROJECT_ROOT / "results" / "test3_layer1_dataset.csv"
DEFAULT_FUTURES_KLINES_PATH = (
    PROJECT_ROOT / "data" / "raw" / "klines" / "BTCUSDT_15m_2021-01-01_2026-04-13.csv"
)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "test3_layer2_config.json"

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_READINESS_PATH = DEFAULT_RESULTS_DIR / "test3_layer2_readiness.json"
DEFAULT_ABLATION_PATH = DEFAULT_RESULTS_DIR / "test3_layer2_ablation.csv"
DEFAULT_DATASET_PATH = DEFAULT_RESULTS_DIR / "test3_layer2_dataset.csv"


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _load_layer2_config(config_path: Path) -> Layer2Config:
    cfg = Layer2Config()
    if not config_path.exists():
        LOGGER.info("Layer2 config file not found. Using defaults: %s", config_path)
        return cfg

    raw = _read_json(config_path)
    valid_keys = set(cfg.__dataclass_fields__.keys())
    updates = {k: raw[k] for k in raw.keys() if k in valid_keys}
    unknown = sorted(set(raw.keys()).difference(valid_keys))
    if unknown:
        LOGGER.warning("Ignoring unknown Layer2 config keys: %s", unknown)

    return Layer2Config(**{**cfg.__dict__, **updates})


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _blocked_summary(
    status: str,
    reason: str,
    layer1_gate_report: dict[str, Any] | None,
    spot_report: dict[str, Any] | None,
    layer2_config: Layer2Config,
) -> dict[str, Any]:
    return {
        "test": "Test 3 Layer 2 - Basis readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": reason,
        "layer1_gate_report": layer1_gate_report,
        "spot_report": spot_report,
        "layer2_config": layer2_config.__dict__,
    }


def _evaluate_layer1_gate(layer1_eval_json: Path) -> dict[str, Any]:
    if not layer1_eval_json.exists():
        return {
            "pass": False,
            "reason": f"Layer1 eval file not found: {layer1_eval_json}",
            "status": "MISSING_FILE",
            "research_validity": None,
        }

    try:
        payload = _read_json(layer1_eval_json)
    except Exception as exc:  # noqa: BLE001
        return {
            "pass": False,
            "reason": f"Unable to parse Layer1 eval JSON: {exc}",
            "status": "INVALID_JSON",
            "research_validity": None,
        }

    status = str(payload.get("status", "UNKNOWN"))
    research_validity = payload.get("research_validity")

    if status != "PASS":
        return {
            "pass": False,
            "reason": f"Layer1 eval status must be PASS (actual={status})",
            "status": status,
            "research_validity": research_validity,
        }

    if research_validity is not True:
        return {
            "pass": False,
            "reason": "Layer1 eval is not research-valid (research_validity must be true)",
            "status": status,
            "research_validity": research_validity,
        }

    return {
        "pass": True,
        "reason": "Layer1 PASS gate satisfied",
        "status": status,
        "research_validity": research_validity,
        "next_action": payload.get("next_action"),
    }


def _summarize_timeseries(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "rows": 0,
            "min_timestamp": None,
            "max_timestamp": None,
        }

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return {
        "rows": int(len(df)),
        "min_timestamp": ts.min().isoformat() if ts.notna().any() else None,
        "max_timestamp": ts.max().isoformat() if ts.notna().any() else None,
    }


def run_test3_layer2(
    layer1_eval_json: Path = DEFAULT_LAYER1_EVAL_JSON,
    layer1_dataset_csv: Path = DEFAULT_LAYER1_DATASET_CSV,
    futures_klines_file: Path = DEFAULT_FUTURES_KLINES_PATH,
    spot_klines_file: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    save_outputs: bool = True,
) -> dict[str, Any]:
    _setup_logging()
    ensure_ingest_directories()

    layer2_config = _load_layer2_config(config_path)
    layer1_gate_report = _evaluate_layer1_gate(layer1_eval_json)
    if not layer1_gate_report["pass"]:
        summary = _blocked_summary(
            status="BLOCKED_LAYER1_GATE",
            reason=str(layer1_gate_report["reason"]),
            layer1_gate_report=layer1_gate_report,
            spot_report=None,
            layer2_config=layer2_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    if not layer1_dataset_csv.exists():
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason=f"Layer1 dataset not found: {layer1_dataset_csv}",
            layer1_gate_report=layer1_gate_report,
            spot_report=None,
            layer2_config=layer2_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    layer1_dataset_df = pd.read_csv(layer1_dataset_csv)
    if layer1_dataset_df.empty:
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason="Layer1 dataset CSV is empty.",
            layer1_gate_report=layer1_gate_report,
            spot_report=None,
            layer2_config=layer2_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    try:
        futures_df = load_klines_csv(futures_klines_file)
    except Exception as exc:  # noqa: BLE001
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason=f"Failed to load futures klines: {exc}",
            layer1_gate_report=layer1_gate_report,
            spot_report=None,
            layer2_config=layer2_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    if spot_klines_file is None:
        spot_df, spot_report_obj, spot_path = load_latest_spot_klines_csv()
    else:
        spot_path = spot_klines_file
        spot_df, spot_report_obj = load_spot_klines_csv(spot_klines_file)
    spot_report = spot_report_obj.to_dict()

    if not spot_report_obj.ok:
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason="Spot klines input failed schema/quality validation.",
            layer1_gate_report=layer1_gate_report,
            spot_report=spot_report,
            layer2_config=layer2_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    dataset_df = build_layer2_dataset(
        futures_klines_df=futures_df,
        spot_klines_df=spot_df,
        layer1_dataset_df=layer1_dataset_df,
        config=layer2_config,
    )

    quality_report = evaluate_quality_gates(dataset_df=dataset_df, config=layer2_config)
    ablation_df = run_ablation_framework(dataset_df=dataset_df)

    status = "READY_FOR_LAYER2_EVAL" if quality_report["pass"] else "BLOCKED_QUALITY_GATES"
    next_action = (
        "Proceed to Layer 2 evaluation run."
        if quality_report["pass"]
        else "Fix basis data quality gates, then rerun readiness."
    )

    summary = {
        "test": "Test 3 Layer 2 - Basis readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "next_action": next_action,
        "paths": {
            "layer1_eval_json": str(layer1_eval_json),
            "layer1_dataset_csv": str(layer1_dataset_csv),
            "futures_klines_file": str(futures_klines_file),
            "spot_klines_file": str(spot_path) if spot_path else None,
            "config_path": str(config_path),
        },
        "layer1_gate_report": layer1_gate_report,
        "futures_report": _summarize_timeseries(futures_df),
        "spot_report": spot_report,
        "layer2_quality_report": quality_report,
        "ablation_summary": ablation_df.to_dict(orient="records"),
        "dataset_rows": int(len(dataset_df)),
    }

    if save_outputs:
        DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        _save_json(DEFAULT_READINESS_PATH, summary)
        ablation_df.to_csv(DEFAULT_ABLATION_PATH, index=False)
        dataset_df.to_csv(DEFAULT_DATASET_PATH, index=False)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Test 3 Layer 2 readiness bootstrap")
    parser.add_argument("--layer1-eval-json", default=str(DEFAULT_LAYER1_EVAL_JSON))
    parser.add_argument("--layer1-dataset-csv", default=str(DEFAULT_LAYER1_DATASET_CSV))
    parser.add_argument("--futures-klines-file", default=str(DEFAULT_FUTURES_KLINES_PATH))
    parser.add_argument("--spot-klines-file", default="")
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--no-save-outputs", action="store_true")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    result = run_test3_layer2(
        layer1_eval_json=Path(args.layer1_eval_json),
        layer1_dataset_csv=Path(args.layer1_dataset_csv),
        futures_klines_file=Path(args.futures_klines_file),
        spot_klines_file=Path(args.spot_klines_file) if args.spot_klines_file else None,
        config_path=Path(args.config_path),
        save_outputs=not bool(args.no_save_outputs),
    )

    print("=== TEST 3 LAYER 2 READINESS ===")
    print(f"Status:      {result['status']}")
    print(f"Next action: {result.get('next_action', '-')}")
    if "reason" in result:
        print(f"Reason:      {result['reason']}")
    print("Readiness:   results/test3_layer2_readiness.json")
    print("================================")

    if result["status"].startswith("BLOCKED"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
