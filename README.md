# CryptoResearch

Framework riset empiris untuk validasi signal microstructure di Binance BTCUSDT perpetual futures, dengan fokus pada:

- Order Flow Imbalance (OFI)
- Volume Profile (VP)
- Validasi statistik sebelum strategy development

Project ini menggunakan pendekatan gate-based validation:

1. Test 1 - OFI Autocorrelation
2. Test 2 - LVN vs HVN Realized Volatility
3. Test 3 - Conditional OFI at LVN

Jika gate utama gagal, framework tidak lanjut ke strategy build.

## Tujuan Project

Tujuan utama project adalah memastikan bahwa komponen signal benar-benar punya evidence di data real, bukan sekadar asumsi.

- Test 1 menguji apakah OFI punya serial autocorrelation yang signifikan
- Test 2 menguji apakah LVN/HVN dari Volume Profile punya perbedaan realized volatility
- Test 3 menguji apakah kombinasi OFI + VP memberi lift dibanding OFI standalone

Kriteria PASS/FAIL dikunci sebelumnya di COMMITMENT.md dan tidak boleh diubah setelah data dilihat.

## Status Saat Ini

Berdasarkan hasil terbaru di results/test1_results.json:

- Test: Test 1 - OFI Autocorrelation
- Symbol: BTCUSDT
- Timeframe: 15min
- Period: 2025-10-01 s/d 2026-04-13
- n_samples: 18643
- Verdict: PASS
- Next action: Proceed to Test 2

## Struktur Project

```text
CryptoResearch/
|-- README.md
|-- COMMITMENT.md
|-- configs/
|-- data/
|   |-- raw/
|       |-- aggtrades/
|       |-- ofi_15min_2025-10-01_2026-04-13.csv
|-- results/
|   |-- test1_results.json
|   |-- test1_plots/
|-- shared/
|   |-- __init__.py
|   |-- binance_fetch.py
|-- tests/
|   |-- __init__.py
|   |-- test1_ofi_autocorr/
|       |-- __init__.py
|       |-- compute_ofi.py
|       |-- run_test1.py
```

## Environment

Disarankan memakai conda environment `trading`.

- Python: 3.11
- Core packages:
  - requests
  - pandas
  - numpy
  - scipy
  - statsmodels
  - matplotlib
  - tqdm

Contoh instalasi:

```bash
conda activate trading
pip install requests pandas numpy scipy statsmodels matplotlib tqdm
```

## Cara Menjalankan Test 1

Jalankan dari root project:

```bash
python tests/test1_ofi_autocorr/run_test1.py
```

Pipeline yang dijalankan:

1. Memastikan coverage data aggTrades per hari untuk period test
2. Fetch data dari Binance Futures API
3. Jika API diblokir jaringan, otomatis fallback ke Binance public archive (daily ZIP)
4. Hitung OFI 15-minute windows
5. Validasi series (sample size, range, timezone, NaN)
6. Jalankan stationarity check (Augmented Dickey-Fuller)
7. Jalankan Ljung-Box test untuk lags [1, 2, 3, 5, 10]
8. Simpan artifacts (CSV, JSON, plots)

## Output Test 1

Setelah run sukses, output utama:

- data/raw/ofi_15min_2025-10-01_2026-04-13.csv
- results/test1_results.json
- results/test1_plots/acf.png
- results/test1_plots/ofi_distribution.png
- results/test1_plots/ofi_timeseries.png

## Rules dan Reproducibility

- Parameter evaluasi di COMMITMENT.md bersifat locked
- Timestamp diproses dalam UTC
- Aggregasi OFI menggunakan window fixed 15min
- Verdict mengikuti threshold yang sudah dikomit sebelum analisis

## Catatan Data dan Git

File raw data dan artifacts berukuran besar sudah di-ignore dari Git, termasuk:

- data/raw/aggtrades/
- data/raw/ofi_*.csv
- results/test1_plots/
- results/*.json

Ini menjaga repository tetap ringan dan aman dari limit push file besar.

## Next Step

Dengan verdict Test 1 = PASS, langkah berikutnya adalah implementasi dan eksekusi Test 2 (LVN vs HVN Realized Volatility).
