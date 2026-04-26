"""Paper-trading bridge scaffold for Hyperliquid integration.

This script intentionally keeps execution side-effects minimal and focuses on
input validation, signal snapshot preparation, and deterministic logging.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
LOGGER = logging.getLogger(__name__)


def _resolve_execution_path(path: str | Path) -> Path:
    """Resolve absolute path with execution_research-relative fallback."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (EXECUTION_ROOT / p).resolve()


def validate_live_artifacts(hmm_dir: Path) -> dict[str, str]:
    """Validate mandatory HMM artifacts for live inference wiring."""
    required = {
        "hmm_model": hmm_dir / "hmm_model.pkl",
        "scaler": hmm_dir / "scaler.pkl",
        "feature_names": hmm_dir / "feature_names.json",
    }

    missing = [k for k, p in required.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing HMM live artifacts in execution_research/inputs/hmm: "
            f"{missing}"
        )

    return {k: str(v) for k, v in required.items()}


def load_latest_snapshot(layer2_csv: Path) -> dict[str, Any]:
    """Load latest bar snapshot used as input for live decisioning."""
    if not layer2_csv.exists():
        raise FileNotFoundError(f"Layer2 dataset not found: {layer2_csv}")

    df = pd.read_csv(layer2_csv)
    if df.empty:
        raise ValueError(f"Layer2 dataset is empty: {layer2_csv}")
    if "timestamp" not in df.columns or "close" not in df.columns:
        raise ValueError("Layer2 dataset missing required columns: timestamp, close")

    row = df.iloc[-1]
    return {
        "timestamp": str(row["timestamp"]),
        "close": float(row["close"]),
        "l1_size_multiplier": float(row.get("l1_size_multiplier", 1.0)),
        "l2_size_multiplier": float(row.get("l2_size_multiplier", 1.0)),
    }


def append_paper_signal(log_path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON-line signal payload for external bridge consumption."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


def run_live_bridge(args: argparse.Namespace) -> dict[str, Any]:
    """Validate artifacts and emit a deterministic dry-run signal payload."""
    hmm_dir = _resolve_execution_path(args.hmm_dir)
    layer2_csv = _resolve_execution_path(args.layer2_csv)
    out_jsonl = _resolve_execution_path(args.out_jsonl)

    artifacts = validate_live_artifacts(hmm_dir)
    snapshot = load_latest_snapshot(layer2_csv)

    signal_payload = {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "mode": "DRY_RUN",
        "exchange": "Hyperliquid",
        "position_size_btc": float(args.paper_size_btc),
        "snapshot": snapshot,
        "hmm_artifacts": artifacts,
        "note": "Historical backtest must use hmm_regime_history.csv; runtime HMM usage is reserved for live inference.",
    }

    append_paper_signal(out_jsonl, signal_payload)
    LOGGER.info("Paper bridge dry-run payload appended: %s", out_jsonl)

    return {
        "status": "ok",
        "output_jsonl": str(out_jsonl),
        "payload_timestamp": signal_payload["timestamp_utc"],
    }


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper-trading bridge scaffold")
    parser.add_argument("--hmm-dir", type=str, default="inputs/hmm")
    parser.add_argument("--layer2-csv", type=str, default="../results/test3_layer2_dataset.csv")
    parser.add_argument("--out-jsonl", type=str, default="results/paper_trading_signals.jsonl")
    parser.add_argument("--paper-size-btc", type=float, default=0.001)
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    out = run_live_bridge(args)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
