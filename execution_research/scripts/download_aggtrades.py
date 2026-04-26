"""Download Binance Futures aggTrades daily ZIP files."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests
from datetime import date, timedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/"
OUT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "aggtrades_daily"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def download_day(day: date):
    fname = f"BTCUSDT-aggTrades-{day.strftime('%Y-%m-%d')}.zip"
    url = BASE_URL + fname
    out_path = OUT_DIR / fname
    if out_path.exists():
        logger.debug("Already exists: %s", fname)
        return
    resp = requests.get(url, timeout=120)
    if resp.status_code == 404:
        logger.warning("No data for %s", day)
        return
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(resp.content)
    logger.info("Downloaded %s", fname)

if __name__ == "__main__":
    start = date(2021, 1, 1)
    end = date(2024, 12, 31)
    current = start
    while current <= end:
        download_day(current)
        current += timedelta(days=1)
        time.sleep(0.1)  # supaya tidak membebani server
    print("Download selesai.")