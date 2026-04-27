"""Diagnosis: Bandingkan perubahan sinyal baseline vs combined signal."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_ROOT = PROJECT_ROOT / "execution_research"

SIGNAL_FILE = EXECUTION_ROOT / "results" / "daily_execution_signals.csv"
BASELINE_FILE = PROJECT_ROOT / "inputs" / "external_baseline" / "test3_baseline_hmm_ofi_bars.csv"

def main():
    # 1. Baca sinyal gabungan
    combined = pd.read_csv(SIGNAL_FILE, parse_dates=["timestamp"])
    
    # 2. Baca sinyal baseline
    baseline = pd.read_csv(BASELINE_FILE, parse_dates=["timestamp"])
    
    # 3. Merge berdasarkan timestamp
    merged = combined.merge(baseline[["timestamp", "signal"]], on="timestamp", how="inner")
    merged = merged.rename(columns={"signal": "baseline_signal_original"})
    
    # Filter test set (2025-2026)
    test = merged[(merged["timestamp"] >= "2025-01-01") & (merged["timestamp"] <= "2026-04-13")].copy()
    
    # 4. Hitung perubahan sinyal (posisi berubah saat sinyal berbeda dari bar sebelumnya)
    test["combined_change"] = (test["combined_signal"].diff() != 0).astype(int)
    test["baseline_change"] = (test["baseline_signal_original"].diff() != 0).astype(int)
    
    # Bar pertama dihitung sebagai perubahan jika tidak nol
    test.loc[test.index[0], "combined_change"] = int(test.loc[test.index[0], "combined_signal"] != 0)
    test.loc[test.index[0], "baseline_change"] = int(test.loc[test.index[0], "baseline_signal_original"] != 0)
    
    combined_changes = test["combined_change"].sum()
    baseline_changes = test["baseline_change"].sum()
    
    # 5. Hitung berapa kali sinyal berubah secara bersamaan
    simultaneous_changes = ((test["combined_change"] == 1) & (test["baseline_change"] == 1)).sum()
    
    # 6. Estimasi biaya transaksi (2 bps per perubahan)
    # Asumsikan harga rata-rata BTC $90.000 (test set 2025-2026)
    avg_price = 90_000
    fee_per_trade = 2 * 0.0001 * avg_price  # 2 bps × harga
    
    combined_cost = combined_changes * fee_per_trade
    baseline_cost = baseline_changes * fee_per_trade
    
    print(f"Total bar di test set: {len(test)}")
    print(f"\n=== Perubahan Sinyal ===")
    print(f"Combined signal changes: {combined_changes}")
    print(f"Baseline signal changes : {baseline_changes}")
    print(f"Simultaneous changes    : {simultaneous_changes}")
    print(f"Extra changes (combined - baseline): {combined_changes - baseline_changes}")
    
    print(f"\n=== Estimasi Biaya Transaksi (2 bps, asumsi harga BTC ${avg_price:,}) ===")
    print(f"Combined cost: ${combined_cost:,.2f}")
    print(f"Baseline cost: ${baseline_cost:,.2f}")
    print(f"Selisih biaya: ${combined_cost - baseline_cost:,.2f}")
    
    # 7. Distribusi sinyal
    print(f"\n=== Distribusi Sinyal ===")
    print(f"Combined - Long: {(test['combined_signal'] == 1).sum()}, Short: {(test['combined_signal'] == -1).sum()}")
    print(f"Baseline - Long: {(test['baseline_signal_original'] == 1).sum()}, Short: {(test['baseline_signal_original'] == -1).sum()}")
    
    # 8. Cek apakah sinyal selalu sama?
    same_signal = (test["combined_signal"] == test["baseline_signal_original"]).sum()
    print(f"\nSinyal identik antara combined dan baseline: {same_signal} dari {len(test)} ({same_signal/len(test)*100:.1f}%)")

if __name__ == "__main__":
    main()