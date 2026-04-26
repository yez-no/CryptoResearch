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

DEFAULT_LOCK_CSV = PROJECT_ROOT / "configs" / "layer2_lock" / "layer2_lock.csv"
DEFAULT_LOCK_META = PROJECT_ROOT / "configs" / "layer2_lock" / "layer2_lock.meta.json"

DEFAULT_ARTIFACTS: list[tuple[str, str]] = [
    ("layer2_readiness_json", "results/test3_layer2_readiness.json"),
    ("layer2_eval_json", "results/test3_layer2_eval_true.json"),
    ("layer2_eval_metrics_csv", "results/test3_layer2_eval_true_metrics.csv"),
    ("layer2_eval_summary_md", "results/test3_layer2_eval_true_summary.md"),
    ("layer2_dataset_csv", "results/test3_layer2_dataset.csv"),
    ("layer2_ablation_csv", "results/test3_layer2_ablation.csv"),
    ("layer2_config_json", "configs/test3_layer2_config.json"),
    ("layer2_eval_config_json", "configs/test3_layer2_eval_config.json"),
    (
        "spot_klines_csv",
        "data/raw/spot_klines/BTCUSDT_spot_15m_2021-01-01_2026-04-13.csv",
    ),
]

CSV_COLUMNS = [
    "lock_id",
    "artifact_key",
    "artifact_path",
    "artifact_sha256",
    "file_size_bytes",
    "locked_at_utc",
]

META_REQUIRED_KEYS = {
    "lock_id",
    "locked",
    "is_placeholder",
    "readiness_status",
    "eval_status",
    "research_validity",
    "artifact_count",
    "locked_at_utc",
    "lock_csv_sha256",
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


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _default_manifest() -> list[dict[str, str]]:
    return [
        {
            "artifact_key": key,
            "artifact_path": rel_path,
        }
        for key, rel_path in DEFAULT_ARTIFACTS
    ]


def _parse_artifact_args(items: list[str]) -> list[dict[str, str]]:
    if not items:
        return _default_manifest()

    out: list[dict[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --artifact '{item}'. Use artifact_key=path.")
        key, path_str = item.split("=", 1)
        key = key.strip()
        path_str = path_str.strip()
        if not key:
            raise ValueError(f"artifact_key cannot be empty: {item}")
        if not path_str:
            raise ValueError(f"artifact_path cannot be empty: {item}")
        out.append({"artifact_key": key, "artifact_path": path_str})

    seen: set[str] = set()
    for row in out:
        key = row["artifact_key"]
        if key in seen:
            raise ValueError(f"Duplicate artifact_key in manifest: {key}")
        seen.add(key)

    return out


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
        raise ValueError("Layer2 lock meta JSON must be an object")
    missing = sorted(META_REQUIRED_KEYS.difference(meta.keys()))
    if missing:
        raise ValueError(f"Layer2 lock meta JSON missing keys: {missing}")
    return meta


def _extract_eval_snapshot(eval_json_path: Path) -> dict[str, Any]:
    payload = _read_json(eval_json_path)
    metrics = payload.get("metrics", {})
    delta = metrics.get("delta", {}) if isinstance(metrics, dict) else {}

    return {
        "eval_status": payload.get("status"),
        "research_validity": payload.get("research_validity"),
        "next_action": payload.get("next_action"),
        "delta": {
            "net_pnl": delta.get("net_pnl"),
            "expectancy_per_trade": delta.get("expectancy_per_trade"),
            "hit_rate": delta.get("hit_rate"),
            "max_drawdown_pct": delta.get("max_drawdown_pct"),
            "sharpe": delta.get("sharpe"),
            "trade_drop_pct": delta.get("trade_drop_pct"),
        },
    }


def _extract_readiness_status(readiness_json_path: Path) -> str | None:
    payload = _read_json(readiness_json_path)
    status = payload.get("status")
    return str(status) if status is not None else None


def create_layer2_lock(
    lock_id: str,
    artifacts_manifest: list[dict[str, str]],
    lock_csv_path: Path = DEFAULT_LOCK_CSV,
    lock_meta_path: Path = DEFAULT_LOCK_META,
    notes: str = "",
) -> dict[str, Any]:
    if not lock_id.strip():
        raise ValueError("lock_id cannot be empty")
    if not artifacts_manifest:
        raise ValueError("artifacts_manifest cannot be empty")

    lock_csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_meta_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    for item in artifacts_manifest:
        artifact_key = str(item.get("artifact_key", "")).strip()
        artifact_path_raw = str(item.get("artifact_path", "")).strip()
        if not artifact_key:
            raise ValueError(f"artifact_key missing in manifest row: {item}")
        if not artifact_path_raw:
            raise ValueError(f"artifact_path missing in manifest row: {item}")

        abs_path = _resolve_any_path(artifact_path_raw)
        if not abs_path.exists():
            raise FileNotFoundError(f"Missing artifact for lock: {abs_path}")

        manifest_rows.append(
            {
                "artifact_key": artifact_key,
                "artifact_path": _to_display_path(abs_path),
                "artifact_sha256": _sha256_file(abs_path),
                "file_size_bytes": str(abs_path.stat().st_size),
            }
        )

    manifest_rows = sorted(manifest_rows, key=lambda r: r["artifact_key"])
    locked_at = _utc_now_iso()

    with lock_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(
                {
                    "lock_id": lock_id,
                    "artifact_key": row["artifact_key"],
                    "artifact_path": row["artifact_path"],
                    "artifact_sha256": row["artifact_sha256"],
                    "file_size_bytes": row["file_size_bytes"],
                    "locked_at_utc": locked_at,
                }
            )

    eval_row = next((r for r in manifest_rows if r["artifact_key"] == "layer2_eval_json"), None)
    readiness_row = next(
        (r for r in manifest_rows if r["artifact_key"] == "layer2_readiness_json"),
        None,
    )

    if eval_row is None:
        raise ValueError("Manifest must include layer2_eval_json artifact_key")
    if readiness_row is None:
        raise ValueError("Manifest must include layer2_readiness_json artifact_key")

    eval_path = _resolve_any_path(eval_row["artifact_path"])
    readiness_path = _resolve_any_path(readiness_row["artifact_path"])

    eval_snapshot = _extract_eval_snapshot(eval_path)
    readiness_status = _extract_readiness_status(readiness_path)

    meta = {
        "lock_id": lock_id,
        "locked": True,
        "is_placeholder": False,
        "readiness_status": readiness_status,
        "eval_status": eval_snapshot.get("eval_status"),
        "research_validity": eval_snapshot.get("research_validity"),
        "artifact_count": len(manifest_rows),
        "locked_at_utc": locked_at,
        "lock_csv_sha256": _sha256_file(lock_csv_path),
        "next_action": eval_snapshot.get("next_action"),
        "eval_delta_snapshot": eval_snapshot.get("delta"),
        "notes": notes,
    }

    with lock_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "status": "LOCK_CREATED",
        "lock_id": lock_id,
        "artifact_count": len(manifest_rows),
        "lock_csv_path": _to_display_path(lock_csv_path),
        "lock_meta_path": _to_display_path(lock_meta_path),
        "readiness_status": readiness_status,
        "eval_status": eval_snapshot.get("eval_status"),
        "research_validity": eval_snapshot.get("research_validity"),
    }


def validate_layer2_lock(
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
        "lock_id": None,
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

    lock_id = meta.get("lock_id") if meta else None
    report["lock_id"] = lock_id

    if not meta:
        return report

    if bool(meta.get("is_placeholder", False)):
        report["errors"].append("Layer2 lock meta is placeholder (is_placeholder=true).")

    if not bool(meta.get("locked", False)):
        report["errors"].append("Layer2 lock meta has locked=false.")

    if int(meta.get("artifact_count", -1)) != len(rows):
        report["errors"].append(
            f"artifact_count mismatch: meta={meta.get('artifact_count')} rows={len(rows)}"
        )

    expected_lock_csv_hash = str(meta.get("lock_csv_sha256", "")).strip().lower()
    actual_lock_csv_hash = _sha256_file(lock_csv_path)
    if expected_lock_csv_hash != actual_lock_csv_hash:
        report["errors"].append("lock_csv_sha256 in meta does not match lock CSV file hash.")

    eval_row = None
    readiness_row = None

    for i, row in enumerate(rows, start=1):
        row_lock_id = row.get("lock_id")
        if lock_id and row_lock_id != lock_id:
            report["errors"].append(
                f"Row {i} lock_id mismatch: {row_lock_id} != {lock_id}"
            )

        artifact_key = str(row.get("artifact_key") or "").strip()
        artifact_path_raw = str(row.get("artifact_path") or "").strip()
        hash_expected = str(row.get("artifact_sha256") or "").strip().lower()
        size_expected_raw = str(row.get("file_size_bytes") or "").strip()

        if not artifact_key:
            report["errors"].append(f"Row {i} has empty artifact_key.")
            continue
        if not artifact_path_raw:
            report["errors"].append(f"Row {i} has empty artifact_path.")
            continue

        abs_path = _resolve_any_path(artifact_path_raw)
        if not abs_path.exists():
            report["errors"].append(
                f"Row {i} artifact_path not found: {_to_display_path(abs_path)}"
            )
            continue

        actual_hash = _sha256_file(abs_path)
        if hash_expected != actual_hash.lower():
            report["errors"].append(
                f"Row {i} artifact_sha256 mismatch for {artifact_key}."
            )

        try:
            size_expected = int(size_expected_raw)
        except Exception:  # noqa: BLE001
            report["errors"].append(f"Row {i} file_size_bytes invalid: {size_expected_raw}")
            size_expected = -1

        actual_size = int(abs_path.stat().st_size)
        if size_expected != actual_size:
            report["errors"].append(
                f"Row {i} file_size_bytes mismatch for {artifact_key}: {size_expected} != {actual_size}"
            )

        if artifact_key == "layer2_eval_json":
            eval_row = abs_path
        if artifact_key == "layer2_readiness_json":
            readiness_row = abs_path

    if eval_row is None:
        report["errors"].append("Missing required artifact_key: layer2_eval_json")
    else:
        try:
            eval_payload = _read_json(eval_row)
            eval_status = eval_payload.get("status")
            research_validity = eval_payload.get("research_validity")
            if eval_status != "PASS":
                report["errors"].append(
                    f"layer2_eval_json status must be PASS (actual={eval_status})"
                )
            if research_validity is not True:
                report["errors"].append(
                    "layer2_eval_json research_validity must be true"
                )
            if meta.get("eval_status") != eval_status:
                report["warnings"].append(
                    "meta.eval_status differs from layer2_eval_json status"
                )
            if meta.get("research_validity") != research_validity:
                report["warnings"].append(
                    "meta.research_validity differs from layer2_eval_json research_validity"
                )
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(f"Unable to parse layer2_eval_json: {exc}")

    if readiness_row is None:
        report["errors"].append("Missing required artifact_key: layer2_readiness_json")
    else:
        try:
            readiness_payload = _read_json(readiness_row)
            readiness_status = readiness_payload.get("status")
            if readiness_status != "READY_FOR_LAYER2_EVAL":
                report["errors"].append(
                    "layer2_readiness_json status must be READY_FOR_LAYER2_EVAL "
                    f"(actual={readiness_status})"
                )
            if meta.get("readiness_status") != readiness_status:
                report["warnings"].append(
                    "meta.readiness_status differs from layer2_readiness_json status"
                )
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(f"Unable to parse layer2_readiness_json: {exc}")

    if not report["errors"]:
        report["valid"] = True
        report["status"] = "VALID"

    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Layer2 artifact lock utility")
    subparsers = parser.add_subparsers(dest="command", required=True)

    lock_parser = subparsers.add_parser("lock", help="Create Layer2 lock artifacts")
    lock_parser.add_argument("--lock-id", required=True)
    lock_parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Artifact in artifact_key=path format. Repeatable. Uses defaults when omitted.",
    )
    lock_parser.add_argument("--notes", default="")
    lock_parser.add_argument("--csv-path", default=str(DEFAULT_LOCK_CSV))
    lock_parser.add_argument("--meta-path", default=str(DEFAULT_LOCK_META))

    validate_parser = subparsers.add_parser("validate", help="Validate Layer2 lock artifacts")
    validate_parser.add_argument("--csv-path", default=str(DEFAULT_LOCK_CSV))
    validate_parser.add_argument("--meta-path", default=str(DEFAULT_LOCK_META))
    validate_parser.add_argument("--print-json", action="store_true")

    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    meta_path = Path(args.meta_path)

    if args.command == "lock":
        manifest = _parse_artifact_args(args.artifact)
        result = create_layer2_lock(
            lock_id=args.lock_id,
            artifacts_manifest=manifest,
            lock_csv_path=csv_path,
            lock_meta_path=meta_path,
            notes=args.notes,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "validate":
        result = validate_layer2_lock(lock_csv_path=csv_path, lock_meta_path=meta_path)
        if args.print_json or not result["valid"]:
            print(json.dumps(result, indent=2))
        else:
            print(f"VALID layer2 lock: {result['lock_id']}")
        if not result["valid"]:
            raise SystemExit(1)
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()