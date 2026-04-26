"""Build HMM regime history artifact for execution research.

This script reads existing HMM model/scaler/features from the copied HMM project,
computes forward-filtered regime probabilities, and exports:
- inputs/hmm/hmm_regime_history.csv
- inputs/hmm/hmm_model.pkl
- inputs/hmm/scaler.pkl
- inputs/hmm/feature_names.json
- inputs/hmm/provenance.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
HMM_PROJECT_ROOT = EXECUTION_ROOT / "inputs" / "Hmm" / "btc_hmm_forecast"
TARGET_HMM_DIR = EXECUTION_ROOT / "inputs" / "hmm"
LOGGER = logging.getLogger(__name__)

# Import forward-safe regime inference helpers from copied HMM project.
if str(HMM_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(HMM_PROJECT_ROOT))
from src.model.hmm_model import get_regime_probabilities, label_regimes  # noqa: E402


def _sha256(path: Path) -> str:
    """Compute SHA256 checksum for reproducibility metadata."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_regime_history(force: bool = False) -> dict[str, Any]:
    """Generate regime history CSV and mirror core model artifacts into target folder."""
    src_model = HMM_PROJECT_ROOT / "models" / "hmm_model.pkl"
    src_scaler = HMM_PROJECT_ROOT / "models" / "scaler.pkl"
    src_features = HMM_PROJECT_ROOT / "data" / "processed" / "BTCUSDT_1d_features.csv"

    for p in [src_model, src_scaler, src_features]:
        if not p.exists():
            raise FileNotFoundError(f"Required source artifact missing: {p}")

    df = pd.read_csv(src_features)
    if df.empty:
        raise ValueError(f"Feature CSV is empty: {src_features}")
    if "timestamp" not in df.columns:
        raise ValueError("Feature CSV missing timestamp column")

    feature_names = [c for c in df.columns if c != "timestamp"]
    if len(feature_names) < 2:
        raise ValueError("Feature CSV does not contain enough feature columns")

    timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    invalid_ts = int(timestamps.isna().sum())
    if invalid_ts > 0:
        raise ValueError(f"Feature CSV has invalid timestamps: {invalid_ts}")

    x_raw = df[feature_names].apply(pd.to_numeric, errors="coerce")
    invalid_rows = int(x_raw.isna().any(axis=1).sum())
    if invalid_rows > 0:
        raise ValueError(f"Feature CSV has invalid numeric rows: {invalid_rows}")

    scaler = joblib.load(src_scaler)
    model = joblib.load(src_model)
    x_scaled = scaler.transform(x_raw.to_numpy(dtype=np.float64))

    proba = get_regime_probabilities(model, x_scaled)
    states = np.argmax(proba, axis=1).astype(int)
    confidence = np.max(proba, axis=1).astype(np.float64)
    regime_labels = label_regimes(model, feature_names=feature_names)

    out = pd.DataFrame(
        {
            "timestamp": timestamps,
            "state": states,
            "regime_label": [regime_labels[int(s)] for s in states],
            "confidence": confidence,
        }
    )
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    TARGET_HMM_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TARGET_HMM_DIR / "hmm_regime_history.csv"
    feature_json = TARGET_HMM_DIR / "feature_names.json"
    out_model = TARGET_HMM_DIR / "hmm_model.pkl"
    out_scaler = TARGET_HMM_DIR / "scaler.pkl"
    provenance_json = TARGET_HMM_DIR / "provenance.json"

    if out_csv.exists() and not force:
        raise FileExistsError(
            f"Target regime history already exists: {out_csv}. Use --force to overwrite."
        )

    out.to_csv(out_csv, index=False)
    feature_json.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    shutil.copyfile(src_model, out_model)
    shutil.copyfile(src_scaler, out_scaler)

    provenance = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "method": "forward_algorithm",
        "source": {
            "hmm_project_root": str(HMM_PROJECT_ROOT),
            "feature_csv": str(src_features),
            "model_pkl": str(src_model),
            "scaler_pkl": str(src_scaler),
        },
        "hashes": {
            "feature_csv_sha256": _sha256(src_features),
            "model_pkl_sha256": _sha256(src_model),
            "scaler_pkl_sha256": _sha256(src_scaler),
            "regime_history_sha256": _sha256(out_csv),
        },
        "rows": int(len(out)),
        "columns": list(out.columns),
        "feature_names": feature_names,
        "state_to_regime": {str(k): v for k, v in regime_labels.items()},
    }
    provenance_json.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    LOGGER.info("Regime history generated with %s rows", len(out))
    return {
        "status": "ok",
        "regime_history_csv": str(out_csv),
        "feature_names_json": str(feature_json),
        "model_pkl": str(out_model),
        "scaler_pkl": str(out_scaler),
        "provenance_json": str(provenance_json),
        "rows": int(len(out)),
    }


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build HMM regime history CSV for execution research")
    parser.add_argument("--force", action="store_true", help="Overwrite existing target artifacts")
    return parser


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _cli_parser().parse_args()
    out = build_regime_history(force=bool(args.force))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
