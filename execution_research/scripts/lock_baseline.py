"""Lock baseline external artifact with SHA256 checksum and key metrics."""

import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = PROJECT_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"
LOCK_DIR = PROJECT_ROOT / "execution_research" / "locks"

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    LOCK_DIR.mkdir(parents=True, exist_ok=True)

    checksum = sha256_of_file(BASELINE_PATH)

    lock_data = {
        "lock_id": "baseline_external_2026_04_26",
        "locked": True,
        "artifact_path": str(BASELINE_PATH.relative_to(PROJECT_ROOT)),
        "artifact_sha256": checksum,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": "Baseline eksternal HMM+OFI bars. Digunakan sebagai sinyal entry utama dengan overlay sizing L1×L2.",
        "metrics": {
            "n_trades": 44905,
            "coverage": "2021-01-01 to 2026-04-13"
        }
    }

    lock_path = LOCK_DIR / "baseline_entry_lock.json"
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump(lock_data, f, indent=2)

    print(f"Baseline locked: {lock_path}")
    print(f"SHA256: {checksum}")

if __name__ == "__main__":
    main()