from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_LOCK_CSV = PROJECT_ROOT / "configs" / "baseline_lock" / "baseline_lock.csv"
DEFAULT_LOCK_META = PROJECT_ROOT / "configs" / "baseline_lock" / "baseline_lock.meta.json"

CSV_COLUMNS = [
    "baseline_id",
    "metric_name",
    "metric_value",
    "source_artifact_path",
    "locked_at_utc",
]

META_REQUIRED_KEYS = {
    "baseline_id",
    "locked",
    "is_placeholder",
    "source_artifact_path",
    "source_artifact_sha256",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve_any_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_placeholder_lock(
    lock_csv_path: Path = DEFAULT_LOCK_CSV,
    lock_meta_path: Path = DEFAULT_LOCK_META,
    force: bool = False,
) -> dict[str, Any]:
    lock_csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_meta_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and (lock_csv_path.exists() or lock_meta_path.exists()):
        raise FileExistsError(
            "Lock files already exist. Use force=True to overwrite placeholder artifacts."
        )

    with lock_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()

    placeholder_meta = {
        "baseline_id": "UNSET",
        "locked": False,
        "is_placeholder": True,
        "source_artifact_path": None,
        "source_artifact_sha256": None,
        "created_at_utc": _utc_now_iso(),
        "notes": "Placeholder lock. Replace with real baseline lock before Layer 1 run.",
    }
    with lock_meta_path.open("w", encoding="utf-8") as f:
        json.dump(placeholder_meta, f, indent=2)

    return {
        "status": "PLACEHOLDER_CREATED",
        "lock_csv_path": _to_display_path(lock_csv_path),
        "lock_meta_path": _to_display_path(lock_meta_path),
    }


def _read_lock_rows(lock_csv_path: Path) -> list[dict[str, str]]:
    with lock_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])
        if cols != CSV_COLUMNS:
            raise ValueError(
                f"Lock CSV columns mismatch. Expected {CSV_COLUMNS}, got {cols}"
            )
        return list(reader)


def _read_lock_meta(lock_meta_path: Path) -> dict[str, Any]:
    with lock_meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError("Lock meta JSON must be an object")
    missing = sorted(META_REQUIRED_KEYS.difference(meta.keys()))
    if missing:
        raise ValueError(f"Lock meta JSON missing keys: {missing}")
    return meta


def validate_baseline_lock(
    lock_csv_path: Path = DEFAULT_LOCK_CSV,
    lock_meta_path: Path = DEFAULT_LOCK_META,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "valid": False,
        "status": "INVALID",
        "errors": [],
        "warnings": [],
        "lock_csv_path": _to_display_path(lock_csv_path),
        "lock_meta_path": _to_display_path(lock_meta_path),
        "baseline_id": None,
    }

    if not lock_csv_path.exists() or not lock_meta_path.exists():
        report["status"] = "MISSING_ARTIFACTS"
        if not lock_csv_path.exists():
            report["errors"].append(f"Missing lock CSV: {_to_display_path(lock_csv_path)}")
        if not lock_meta_path.exists():
            report["errors"].append(f"Missing lock meta: {_to_display_path(lock_meta_path)}")
        return report

    try:
        rows = _read_lock_rows(lock_csv_path)
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"Invalid lock CSV: {exc}")
        rows = []

    try:
        meta = _read_lock_meta(lock_meta_path)
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"Invalid lock meta JSON: {exc}")
        meta = {}

    baseline_id = meta.get("baseline_id")
    report["baseline_id"] = baseline_id

    if not meta:
        return report

    if bool(meta.get("is_placeholder", False)):
        report["errors"].append("Lock meta is still placeholder (is_placeholder=true).")

    if not bool(meta.get("locked", False)):
        report["errors"].append("Lock meta has locked=false.")

    source_artifact_raw = meta.get("source_artifact_path")
    source_hash_expected = meta.get("source_artifact_sha256")

    if not source_artifact_raw:
        report["errors"].append("source_artifact_path is missing in lock meta.")
    else:
        source_artifact_path = _resolve_any_path(str(source_artifact_raw))
        if not source_artifact_path.exists():
            report["errors"].append(
                f"source_artifact_path not found: {_to_display_path(source_artifact_path)}"
            )
        else:
            actual_hash = _sha256_file(source_artifact_path)
            if not source_hash_expected:
                report["errors"].append("source_artifact_sha256 is missing in lock meta.")
            elif str(source_hash_expected).lower() != actual_hash.lower():
                report["errors"].append(
                    "source_artifact_sha256 does not match actual source file hash."
                )

    if not rows:
        report["errors"].append("Lock CSV has no metric rows.")
    else:
        for i, row in enumerate(rows, start=1):
            row_baseline_id = row.get("baseline_id")
            if baseline_id and row_baseline_id != baseline_id:
                report["errors"].append(
                    f"Row {i} baseline_id mismatch: {row_baseline_id} != {baseline_id}"
                )

            metric_name = (row.get("metric_name") or "").strip()
            if not metric_name:
                report["errors"].append(f"Row {i} has empty metric_name.")

            metric_raw = row.get("metric_value")
            try:
                metric_val = float(metric_raw)
            except Exception:  # noqa: BLE001
                report["errors"].append(
                    f"Row {i} metric_value is not numeric: {metric_raw}"
                )
                continue
            if not (metric_val == metric_val and abs(metric_val) != float("inf")):
                report["errors"].append(f"Row {i} metric_value is not finite: {metric_raw}")

    if not report["errors"]:
        report["valid"] = True
        report["status"] = "VALID"
    return report


def _parse_metric_args(metric_args: list[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for item in metric_args:
        if "=" not in item:
            raise ValueError(f"Invalid metric format '{item}'. Use name=value.")
        name, value = item.split("=", 1)
        metric_name = name.strip()
        if not metric_name:
            raise ValueError(f"Metric name cannot be empty: {item}")
        metric_val = float(value)
        if not (metric_val == metric_val and abs(metric_val) != float("inf")):
            raise ValueError(f"Metric value must be finite: {item}")
        metrics[metric_name] = metric_val
    if not metrics:
        raise ValueError("At least one metric is required to create a lock.")
    return metrics


def create_baseline_lock(
    baseline_id: str,
    source_artifact_path: Path,
    metrics: dict[str, float],
    lock_csv_path: Path = DEFAULT_LOCK_CSV,
    lock_meta_path: Path = DEFAULT_LOCK_META,
    notes: str = "",
) -> dict[str, Any]:
    if not baseline_id.strip():
        raise ValueError("baseline_id cannot be empty")
    if not source_artifact_path.exists():
        raise FileNotFoundError(f"source_artifact_path does not exist: {source_artifact_path}")

    lock_csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_meta_path.parent.mkdir(parents=True, exist_ok=True)

    locked_at = _utc_now_iso()
    source_hash = _sha256_file(source_artifact_path)
    source_display_path = _to_display_path(source_artifact_path)

    with lock_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for metric_name, metric_value in metrics.items():
            writer.writerow(
                {
                    "baseline_id": baseline_id,
                    "metric_name": metric_name,
                    "metric_value": f"{metric_value:.12g}",
                    "source_artifact_path": source_display_path,
                    "locked_at_utc": locked_at,
                }
            )

    meta = {
        "baseline_id": baseline_id,
        "locked": True,
        "is_placeholder": False,
        "source_artifact_path": source_display_path,
        "source_artifact_sha256": source_hash,
        "locked_at_utc": locked_at,
        "metrics_count": len(metrics),
        "notes": notes,
    }
    with lock_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "status": "LOCK_CREATED",
        "baseline_id": baseline_id,
        "source_artifact_path": source_display_path,
        "metrics_count": len(metrics),
        "lock_csv_path": _to_display_path(lock_csv_path),
        "lock_meta_path": _to_display_path(lock_meta_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Baseline lock contract utility for Test 3 Layer 1")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Create placeholder lock artifacts")
    init_parser.add_argument("--csv-path", default=str(DEFAULT_LOCK_CSV))
    init_parser.add_argument("--meta-path", default=str(DEFAULT_LOCK_META))
    init_parser.add_argument("--force", action="store_true")

    validate_parser = subparsers.add_parser("validate", help="Validate lock artifacts")
    validate_parser.add_argument("--csv-path", default=str(DEFAULT_LOCK_CSV))
    validate_parser.add_argument("--meta-path", default=str(DEFAULT_LOCK_META))
    validate_parser.add_argument("--print-json", action="store_true")

    lock_parser = subparsers.add_parser("lock", help="Create real lock from source artifact + metrics")
    lock_parser.add_argument("--baseline-id", required=True)
    lock_parser.add_argument("--source-artifact", required=True)
    lock_parser.add_argument(
        "--metric",
        action="append",
        default=[],
        help="Metric in name=value format. Repeat for multiple metrics.",
    )
    lock_parser.add_argument("--notes", default="")
    lock_parser.add_argument("--csv-path", default=str(DEFAULT_LOCK_CSV))
    lock_parser.add_argument("--meta-path", default=str(DEFAULT_LOCK_META))

    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    meta_path = Path(args.meta_path)

    if args.command == "init":
        result = initialize_placeholder_lock(
            lock_csv_path=csv_path,
            lock_meta_path=meta_path,
            force=bool(args.force),
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "validate":
        result = validate_baseline_lock(lock_csv_path=csv_path, lock_meta_path=meta_path)
        if args.print_json or not result["valid"]:
            print(json.dumps(result, indent=2))
        else:
            print(f"VALID baseline lock: {result['baseline_id']}")
        if not result["valid"]:
            raise SystemExit(1)
        return

    if args.command == "lock":
        metrics = _parse_metric_args(args.metric)
        source_path = _resolve_any_path(args.source_artifact)
        result = create_baseline_lock(
            baseline_id=args.baseline_id,
            source_artifact_path=source_path,
            metrics=metrics,
            lock_csv_path=csv_path,
            lock_meta_path=meta_path,
            notes=args.notes,
        )
        print(json.dumps(result, indent=2))
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
