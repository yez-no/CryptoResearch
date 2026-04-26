"""Hyperliquid Paper Trading Simulator (Local Mode).

Membaca sinyal dari daily_execution_signals.csv (baris terakhir),
mensimulasikan eksekusi dengan harga live dari endpoint publik Hyperliquid,
dan mencatat transaksi virtual untuk audit.
Tidak memerlukan API key/secret.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# --- Setup Path ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"
sys.path.insert(0, str(PROJECT_ROOT))

# --- Configuration ---
SIGNAL_FILE = EXECUTION_ROOT / "results" / "daily_execution_signals.csv"
LOG_FILE = EXECUTION_ROOT / "results" / "paper_trades_log.csv"
STATE_FILE = EXECUTION_ROOT / "results" / "paper_trading_state.json"
HYPERLIQUID_TESTNET_INFO = "https://api.hyperliquid-testnet.xyz/info"
MIN_ORDER_SIZE = 0.0001  # 0.0001 BTC
COOLDOWN_SECONDS = 15 * 60  # Jangan eksekusi lebih dari sekali tiap 15 menit

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(EXECUTION_ROOT / "results" / "bridge.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
LOGGER = logging.getLogger(__name__)


def fetch_mid_price() -> float | None:
    """Ambil harga tengah BTC dari buku order publik Hyperliquid testnet."""
    payload = {"type": "l2Book", "coin": "BTC"}
    try:
        resp = requests.post(HYPERLIQUID_TESTNET_INFO, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        bids = data["levels"][0]
        asks = data["levels"][1]
        best_bid = float(bids[0]["px"])
        best_ask = float(asks[0]["px"])
        return (best_bid + best_ask) / 2.0
    except Exception as e:
        LOGGER.error(f"Gagal fetch harga: {e}")
        return None


def load_state() -> dict:
    """Muat posisi virtual terakhir dari state file."""
    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"position": 0.0, "last_executed_signal": None, "last_timestamp": None}


def save_state(state: dict):
    """Simpan posisi virtual ke state file."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def record_trade(signal, target_size, prev_position, fill_price, executed_delta, regime):
    """Catat transaksi virtual ke file log."""
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "signal": signal,
        "target_size": target_size,
        "previous_position": prev_position,
        "fill_price": fill_price,
        "executed_delta": executed_delta,
        "regime": regime,
        "mode": "simulated"
    }

    log_df = pd.DataFrame([log_entry])
    if LOG_FILE.exists():
        log_df.to_csv(LOG_FILE, mode='a', header=False, index=False)
    else:
        log_df.to_csv(LOG_FILE, index=False)

    LOGGER.info(f"Transaksi virtual tercatat: delta={executed_delta:.6f}, harga={fill_price:.2f}")


def main():
    LOGGER.info("=== Paper Trading Simulator (Local Mode) ===")

    # 1. Cek ketersediaan file sinyal
    if not SIGNAL_FILE.exists():
        LOGGER.error("File sinyal tidak ditemukan: %s", SIGNAL_FILE)
        return

    # 2. Baca sinyal terbaru
    df = pd.read_csv(SIGNAL_FILE)
    latest = df.iloc[-1]
    target_size = float(latest["final_size"])
    signal_used = int(latest["combined_signal"])
    regime = str(latest["regime"])

    LOGGER.info(f"Sinyal terbaru: Regime={regime}, Target Size={target_size:.6f}")

    # 3. Muat posisi virtual sebelumnya
    state = load_state()
    current_position = float(state["position"])
    last_signal = state.get("last_executed_signal")
    last_ts = state.get("last_timestamp")

    # 4. Hindari eksekusi berulang untuk sinyal yang sama dalam 15 menit
    if last_ts is not None:
        last_dt = datetime.fromisoformat(last_ts)
        elapsed = (datetime.now(timezone.utc) - last_dt).total_seconds()
        if elapsed < COOLDOWN_SECONDS and signal_used == last_signal:
            LOGGER.info(f"Cooldown aktif ({elapsed:.0f}s < {COOLDOWN_SECONDS}s), sinyal sama. Melewati.")
            return

    # 5. Hitung selisih posisi
    delta = target_size - current_position

    if abs(delta) < MIN_ORDER_SIZE:
        LOGGER.info("Tidak ada perubahan posisi yang signifikan.")
        return

    # 6. Ambil harga live
    fill_price = fetch_mid_price()
    if fill_price is None:
        LOGGER.error("Tidak bisa mendapatkan harga live. Eksekusi dibatalkan.")
        return

    # 7. Simulasikan eksekusi
    side = "BUY" if delta > 0 else "SELL"
    LOGGER.info(f"[SIMULASI] {side} {abs(delta):.6f} BTC @ {fill_price:.2f}")

    # 8. Perbarui posisi virtual
    new_position = target_size
    state["position"] = new_position
    state["last_executed_signal"] = signal_used
    state["last_timestamp"] = datetime.now(timezone.utc).isoformat()
    save_state(state)

    # 9. Catat transaksi
    record_trade(signal_used, target_size, current_position, fill_price, delta, regime)

    LOGGER.info(f"Posisi virtual baru: {new_position:.6f} BTC")


if __name__ == "__main__":
    main()