"""Analyze trade distribution (signal changes) over time from combined signals."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIGNAL_FILE = PROJECT_ROOT / "execution_research" / "results" / "daily_execution_signals.csv"
OUTPUT_FILE = PROJECT_ROOT / "execution_research" / "results" / "trade_distribution_by_month.csv"

def main():
    if not SIGNAL_FILE.exists():
        print(f"File sinyal tidak ditemukan: {SIGNAL_FILE}")
        return

    df = pd.read_csv(SIGNAL_FILE, parse_dates=["timestamp"])
    print(f"Total baris: {len(df)}")
    print(f"Rentang waktu: {df['timestamp'].min()} s/d {df['timestamp'].max()}")

    # Tandai perubahan sinyal (entry baru atau flip)
    df["signal_change"] = df["combined_signal"].diff().fillna(0) != 0
    # Bar pertama selalu dihitung sebagai trade jika sinyal ≠ 0
    df.loc[0, "signal_change"] = df.loc[0, "combined_signal"] != 0

    trades = df[df["signal_change"]].copy()
    trades["month"] = trades["timestamp"].dt.to_period("M")

    monthly = trades.groupby("month").agg(
        total_trades=("signal_change", "sum"),
        long_entries=("combined_signal", lambda x: (x == 1).sum()),
        short_entries=("combined_signal", lambda x: (x == -1).sum()),
    )

    print(f"\nTotal trades (perubahan sinyal): {len(trades)}")
    print("\nDistribusi per bulan (10 teratas):")
    print(monthly.head(10))

    # Simpan ke CSV
    monthly.to_csv(OUTPUT_FILE)
    print(f"\nFile lengkap disimpan di: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()