from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test3_layers.baseline_lock import (  # noqa: E402
    DEFAULT_LOCK_CSV,
    DEFAULT_LOCK_META,
    initialize_placeholder_lock,
    validate_baseline_lock,
)
from tests.test3_layers.data_ingest import (  # noqa: E402
    ensure_ingest_directories,
    load_funding_csv,
    load_latest_funding_csv,
    load_latest_open_interest_csv,
    load_open_interest_csv,
)
from tests.test3_layers.layer1_funding_oi import (  # noqa: E402
    Layer1Config,
    build_layer1_dataset,
    evaluate_quality_gates,
    load_klines_csv,
    run_ablation_framework,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_KLINES_PATH = PROJECT_ROOT / "data" / "raw" / "klines" / "BTCUSDT_15m_2021-01-01_2026-04-13.csv"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "test3_layer1_config.json"

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_READINESS_PATH = DEFAULT_RESULTS_DIR / "test3_layer1_readiness.json"
DEFAULT_ABLATION_PATH = DEFAULT_RESULTS_DIR / "test3_layer1_ablation.csv"
DEFAULT_DATASET_PATH = DEFAULT_RESULTS_DIR / "test3_layer1_dataset.csv"


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _load_layer1_config(config_path: Path) -> Layer1Config:
    cfg = Layer1Config()
    if not config_path.exists():
        LOGGER.info("Layer1 config file not found. Using defaults: %s", config_path)
        return cfg

    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Layer1 config must be a JSON object: {config_path}")

    valid_keys = set(cfg.__dataclass_fields__.keys())
    updates = {k: raw[k] for k in raw.keys() if k in valid_keys}
    unknown = sorted(set(raw.keys()).difference(valid_keys))
    if unknown:
        LOGGER.warning("Ignoring unknown Layer1 config keys: %s", unknown)

    return Layer1Config(**{**cfg.__dict__, **updates})


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _blocked_summary(
    status: str,
    reason: str,
    baseline_lock_report: dict[str, Any] | None,
    funding_report: dict[str, Any] | None,
    open_interest_report: dict[str, Any] | None,
    layer1_config: Layer1Config,
) -> dict[str, Any]:
    return {
        "test": "Test 3 Layer 1 - Funding/OI readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": reason,
        "baseline_lock_report": baseline_lock_report,
        "funding_report": funding_report,
        "open_interest_report": open_interest_report,
        "layer1_config": layer1_config.__dict__,
    }


def run_test3_layer1(
    baseline_lock_csv: Path = DEFAULT_LOCK_CSV,
    baseline_lock_meta: Path = DEFAULT_LOCK_META,
    klines_file: Path = DEFAULT_KLINES_PATH,
    funding_file: Path | None = None,
    open_interest_file: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    init_lock_template: bool = False,
    force_init: bool = False,
    save_outputs: bool = True,
) -> dict[str, Any]:
    _setup_logging()
    ensure_ingest_directories()

    if init_lock_template:
        init_result = initialize_placeholder_lock(
            lock_csv_path=baseline_lock_csv,
            lock_meta_path=baseline_lock_meta,
            force=force_init,
        )
        summary = {
            "test": "Test 3 Layer 1 - Funding/OI readiness",
            "date_run": datetime.now(timezone.utc).isoformat(),
            "status": "LOCK_TEMPLATE_CREATED",
            "detail": init_result,
            "next_action": "Fill real baseline lock from real source artifact before Layer 1 run.",
        }
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    layer1_config = _load_layer1_config(config_path)

    baseline_report = validate_baseline_lock(
        lock_csv_path=baseline_lock_csv,
        lock_meta_path=baseline_lock_meta,
    )
    if not baseline_report["valid"]:
        summary = _blocked_summary(
            status="BLOCKED_BASELINE_LOCK",
            reason="Baseline lock contract is invalid or missing.",
            baseline_lock_report=baseline_report,
            funding_report=None,
            open_interest_report=None,
            layer1_config=layer1_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    if funding_file is None:
        funding_df, funding_report_obj, funding_path = load_latest_funding_csv()
    else:
        funding_path = funding_file
        funding_df, funding_report_obj = load_funding_csv(funding_file)
    funding_report = funding_report_obj.to_dict()

    if open_interest_file is None:
        oi_df, oi_report_obj, oi_path = load_latest_open_interest_csv()
    else:
        oi_path = open_interest_file
        oi_df, oi_report_obj = load_open_interest_csv(open_interest_file)
    open_interest_report = oi_report_obj.to_dict()

    if not funding_report_obj.ok or not oi_report_obj.ok:
        summary = _blocked_summary(
            status="BLOCKED_INPUT_DATA",
            reason="Funding or Open Interest input failed schema/quality validation.",
            baseline_lock_report=baseline_report,
            funding_report=funding_report,
            open_interest_report=open_interest_report,
            layer1_config=layer1_config,
        )
        if save_outputs:
            _save_json(DEFAULT_READINESS_PATH, summary)
        return summary

    klines_df = load_klines_csv(klines_file)
    dataset_df = build_layer1_dataset(
        klines_df=klines_df,
        funding_df=funding_df,
        open_interest_df=oi_df,
        config=layer1_config,
    )

    quality_report = evaluate_quality_gates(dataset_df=dataset_df, config=layer1_config)
    ablation_df = run_ablation_framework(dataset_df=dataset_df)

    status = "READY_FOR_LAYER1_EVAL" if quality_report["pass"] else "BLOCKED_QUALITY_GATES"
    next_action = (
        "Proceed to Layer 1 evaluation run."
        if quality_report["pass"]
        else "Fix data quality gates, then rerun readiness."
    )

    summary = {
        "test": "Test 3 Layer 1 - Funding/OI readiness",
        "date_run": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "next_action": next_action,
        "paths": {
            "baseline_lock_csv": str(baseline_lock_csv),
            "baseline_lock_meta": str(baseline_lock_meta),
            "klines_file": str(klines_file),
            "funding_file": str(funding_path) if funding_path else None,
            "open_interest_file": str(oi_path) if oi_path else None,
            "config_path": str(config_path),
        },
        "baseline_lock_report": baseline_report,
        "funding_report": funding_report,
        "open_interest_report": open_interest_report,
        "layer1_quality_report": quality_report,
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
    parser = argparse.ArgumentParser(description="Run Test 3 Layer 1 readiness bootstrap")
    parser.add_argument("--baseline-lock-csv", default=str(DEFAULT_LOCK_CSV))
    parser.add_argument("--baseline-lock-meta", default=str(DEFAULT_LOCK_META))
    parser.add_argument("--klines-file", default=str(DEFAULT_KLINES_PATH))
    parser.add_argument("--funding-file", default=None)
    parser.add_argument("--open-interest-file", default=None)
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--init-lock-template", action="store_true")
    parser.add_argument("--force-init", action="store_true")
    parser.add_argument("--no-save-outputs", action="store_true")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    result = run_test3_layer1(
        baseline_lock_csv=Path(args.baseline_lock_csv),
        baseline_lock_meta=Path(args.baseline_lock_meta),
        klines_file=Path(args.klines_file),
        funding_file=Path(args.funding_file) if args.funding_file else None,
        open_interest_file=Path(args.open_interest_file) if args.open_interest_file else None,
        config_path=Path(args.config_path),
        init_lock_template=bool(args.init_lock_template),
        force_init=bool(args.force_init),
        save_outputs=not bool(args.no_save_outputs),
    )

    print("=== TEST 3 LAYER 1 READINESS ===")
    print(f"Status:      {result['status']}")
    print(f"Next action: {result.get('next_action', '-')}")
    if "reason" in result:
        print(f"Reason:      {result['reason']}")
    print("Readiness:   results/test3_layer1_readiness.json")
    print("================================")

    if result["status"].startswith("BLOCKED"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
