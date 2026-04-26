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

from tests.test3_layers.layer2_lock import (  # noqa: E402
    DEFAULT_LOCK_CSV as DEFAULT_LAYER2_LOCK_CSV,
)
from tests.test3_layers.layer2_lock import (  # noqa: E402
    DEFAULT_LOCK_META as DEFAULT_LAYER2_LOCK_META,
)
from tests.test3_layers.layer2_lock import validate_layer2_lock  # noqa: E402
from tests.test3_layers.layer3_vpin import (  # noqa: E402
    Layer3Config,
    build_layer3_dataset,
    evaluate_quality_gates,
    run_ablation_framework,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_LAYER2_EVAL_JSON = PROJECT_ROOT / "results" / "test3_layer2_eval_true.json"
DEFAULT_LAYER2_DATASET_CSV = PROJECT_ROOT / "results" / "test3_layer2_dataset.csv"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "test3_layer3_config.json"

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_READINESS_PATH = DEFAULT_RESULTS_DIR / "test3_layer3_readiness.json"
DEFAULT_ABLATION_PATH = DEFAULT_RESULTS_DIR / "test3_layer3_ablation.csv"
DEFAULT_DATASET_PATH = DEFAULT_RESULTS_DIR / "test3_layer3_dataset.csv"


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


def _load_layer3_config(config_path: Path) -> Layer3Config:
    cfg = Layer3Config()
    if not config_path.exists():
        LOGGER.info("Layer3 config file not found. Using defaults: %s", config_path)
        return cfg

    raw = _read_json(config_path)
    valid_keys = set(cfg.__dataclass_fields__.keys())
    updates = {k: raw[k] for k in raw.keys() if k in valid_keys}
    unknown = sorted(set(raw.keys()).difference(valid_keys))
    if unknown:
        LOGGER.warning("Ignoring unknown Layer3 config keys: %s", unknown)

    return Layer3Config(**{**cfg.__dict__, **updates})


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _blocked_summary(
    status: str,
    reason: str,
    layer2_lock_report: dict[str, Any] | None,
    layer2_gate_report: dict[str, Any] | None,
    layer3_config: Layer3Config,
) -> dict[str, Any]:
    return {
        "test": "Test 3 Layer 3 - VPIN readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": reason,
        "layer2_lock_report": layer2_lock_report,
        "layer2_gate_report": layer2_gate_report,
        "layer3_config": layer3_config.__dict__,
    }


def _evaluate_layer2_gate(layer2_eval_json: Path) -> dict[str, Any]:
    if not layer2_eval_json.exists():
        return {
            "pass": False,
            "reason": f"Layer2 eval file not found: {layer2_eval_json}",
            "status": "MISSING_FILE",
            "research_validity": None,
        }

    try:
        payload = _read_json(layer2_eval_json)
    except Exception as exc:  # noqa: BLE001
        return {
            "pass": False,
            "reason": f"Unable to parse Layer2 eval JSON: {exc}",
            "status": "INVALID_JSON",
            "research_validity": None,
        }

    status = str(payload.get("status", "UNKNOWN"))
    research_validity = payload.get("research_validity")

    if status != "PASS":
        return {
            "pass": False,
            "reason": f"Layer2 eval status must be PASS (actual={status})",
            "status": status,
            "research_validity": research_validity,
        }

    if research_validity is not True:
        return {
            "pass": False,
            "reason": "Layer2 eval is not research-valid (research_validity must be true)",
            "status": status,
            "research_validity": research_validity,
        }

    return {
        "pass": True,
        "reason": "Layer2 PASS gate satisfied",
        "status": status,
        "research_validity": research_validity,
        "next_action": payload.get("next_action"),
    }


def run_test3_layer3(
    layer2_lock_csv: Path = DEFAULT_LAYER2_LOCK_CSV,
    layer2_lock_meta: Path = DEFAULT_LAYER2_LOCK_META,
    layer2_eval_json: Path = DEFAULT_LAYER2_EVAL_JSON,
    layer2_dataset_csv: Path = DEFAULT_LAYER2_DATASET_CSV,
    config_path: Path = DEFAULT_CONFIG_PATH,
    save_outputs: bool = True,
) -> dict[str, Any]:
    _setup_logging()

    layer3_config = _load_layer3_config(config_path)

    layer2_lock_report = validate_layer2_lock(
        lock_csv_path=layer2_lock_csv,
        lock_meta_path=layer2_lock_meta,
    )
    if not layer2_lock_report.get("valid", False):
        summary = _blocked_summary(
            status="BLOCKED_LAYER2_LOCK",
            reason="Layer2 lock contract is invalid or missing.",
            layer2_lock_report=layer2_lock_report,
            layer2_gate_report=None,
            layer3_config=layer3_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    layer2_gate_report = _evaluate_layer2_gate(layer2_eval_json)
    if not layer2_gate_report["pass"]:
        summary = _blocked_summary(
            status="BLOCKED_LAYER2_GATE",
            reason=str(layer2_gate_report["reason"]),
            layer2_lock_report=layer2_lock_report,
            layer2_gate_report=layer2_gate_report,
            layer3_config=layer3_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    if not layer2_dataset_csv.exists():
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason=f"Layer2 dataset not found: {layer2_dataset_csv}",
            layer2_lock_report=layer2_lock_report,
            layer2_gate_report=layer2_gate_report,
            layer3_config=layer3_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    layer2_dataset_df = pd.read_csv(layer2_dataset_csv)
    if layer2_dataset_df.empty:
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason="Layer2 dataset CSV is empty.",
            layer2_lock_report=layer2_lock_report,
            layer2_gate_report=layer2_gate_report,
            layer3_config=layer3_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    dataset_df = build_layer3_dataset(
        layer2_dataset_df=layer2_dataset_df,
        config=layer3_config,
    )

    quality_report = evaluate_quality_gates(dataset_df=dataset_df, config=layer3_config)
    ablation_df = run_ablation_framework(dataset_df=dataset_df)

    status = "READY_FOR_LAYER3_EVAL" if quality_report["pass"] else "BLOCKED_QUALITY_GATES"
    next_action = (
        "Proceed to Layer 3 evaluation run."
        if quality_report["pass"]
        else "Fix VPIN data quality gates, then rerun readiness."
    )

    summary = {
        "test": "Test 3 Layer 3 - VPIN readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "next_action": next_action,
        "paths": {
            "layer2_lock_csv": str(layer2_lock_csv),
            "layer2_lock_meta": str(layer2_lock_meta),
            "layer2_eval_json": str(layer2_eval_json),
            "layer2_dataset_csv": str(layer2_dataset_csv),
            "config_path": str(config_path),
        },
        "layer2_lock_report": layer2_lock_report,
        "layer2_gate_report": layer2_gate_report,
        "layer3_quality_report": quality_report,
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
    parser = argparse.ArgumentParser(description="Run Test 3 Layer 3 readiness bootstrap")
    parser.add_argument("--layer2-lock-csv", default=str(DEFAULT_LAYER2_LOCK_CSV))
    parser.add_argument("--layer2-lock-meta", default=str(DEFAULT_LAYER2_LOCK_META))
    parser.add_argument("--layer2-eval-json", default=str(DEFAULT_LAYER2_EVAL_JSON))
    parser.add_argument("--layer2-dataset-csv", default=str(DEFAULT_LAYER2_DATASET_CSV))
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--no-save-outputs", action="store_true")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    result = run_test3_layer3(
        layer2_lock_csv=Path(args.layer2_lock_csv),
        layer2_lock_meta=Path(args.layer2_lock_meta),
        layer2_eval_json=Path(args.layer2_eval_json),
        layer2_dataset_csv=Path(args.layer2_dataset_csv),
        config_path=Path(args.config_path),
        save_outputs=not bool(args.no_save_outputs),
    )

    print("=== TEST 3 LAYER 3 READINESS ===")
    print(f"Status:      {result['status']}")
    print(f"Next action: {result.get('next_action', '-')}")
    if "reason" in result:
        print(f"Reason:      {result['reason']}")
    print("Readiness:   results/test3_layer3_readiness.json")
    print("================================")

    if result["status"].startswith("BLOCKED"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
