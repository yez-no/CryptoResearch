# Pre-Test Commitment Document
**Date:** 2026-04-15
**Author:** Azka
**Rule:** Criteria ini TIDAK boleh diubah setelah data di-fetch atau test dirun.

---

## Test 1 — OFI Autocorrelation

**Symbol:** BTCUSDT perp
**Timeframe:** 15 menit
**Period:** 2025-10-01 sampai 2026-04-13
**Minimum sample:** 5000 windows

**PASS jika:**
- Ljung-Box p-value < 0.05 untuk lag 1
- Ljung-Box p-value < 0.05 untuk lag 2

**FAIL jika:**
- p-value > 0.05 untuk semua lags

**Kalau FAIL, action:**
- Coba window 30m dan 1h sebelum conclude framework invalid
- Jika semua window fail -> OFI tidak viable, ganti ke VPIN only

## Test 1 — HASIL

**Date run:** 2026-04-14
**Verdict:** PASS

**Ljung-Box:**
- Lag 1: p = 8.03e-29 (PASS)
- Lag 2: p = 2.97e-29 (PASS)

**ADF stationarity:** confirmed (p = 0.0)
**Samples:** 18,643 windows

**Next:** Proceed to Test 2

---

## Test 2 — LVN vs HVN Realized Volatility

**Symbol:** BTCUSDT perp
**Period eksekusi:** 2021-01-01 sampai 2026-04-13
**Klines timeframe:** 15 menit

**VP window:** 72 jam (fixed, tidak diubah setelah lihat hasil)
**Forward window:** 3 candles (15m)
**LVN threshold:** volume < 30% of median bin volume
**Minimum sample per zone:** 200 observations

**PASS jika:**
- Mann-Whitney p-value < 0.05
- LVN mean vol > HVN mean vol
- Ratio LVN/HVN > 1.2x

**FAIL jika:**
- p-value > 0.05
- atau ratio < 1.1x

**Kalau FAIL, action:**
- Test VP windows alternatif: 24h, 48h, weekly-anchored
- Jika semua fail -> VP zone classification tidak predictive

## Test 2 / 2b — HASIL

- Test 2 baseline 72h: FAIL
- Test 2b spec A/B/C: tidak ada winner untuk dijadikan filter utama
- Keputusan: VP di-deprioritize sebagai primary filter, lanjut dengan arsitektur OFI-led + context layer

---

## Test 3 — Layered Architecture

Urutan layer:
1. Layer 1: Funding + Open Interest context
2. Layer 2: Basis context
3. Layer 3: VPIN context (opsional, hanya jika menambah kualitas)

### Hard Prerequisite: Baseline Lock Contract

Sebelum menjalankan Layer 1, baseline lock wajib valid.

Required artifacts:
- `configs/baseline_lock/baseline_lock.csv`
- `configs/baseline_lock/baseline_lock.meta.json`

Lock dinyatakan valid hanya jika:
- `meta.locked = true`
- `meta.is_placeholder = false`
- `meta.source_artifact_path` ada dan file-nya tersedia
- `meta.source_artifact_sha256` cocok dengan hash aktual file source
- Semua `metric_value` pada CSV finite (bukan NaN/inf)
- `baseline_id` di CSV dan meta konsisten

Jika lock tidak valid -> status `BLOCKED_BASELINE_LOCK` dan Layer 1 tidak boleh dirun.

### Layer 1 — Funding + Open Interest (L1)

Komponen teknik:
- As-of backward join ke klines 15m (no look-ahead)
- Rolling percentile features (window default 672 bar):
  - `funding_abs_pct_rank` dari `abs(funding_rate)`
  - `oi_delta_pct_rank` dari perubahan open interest
- Regime candidate:
  - `funding_abs_pct_rank >= 0.80` dan `oi_delta_pct_rank >= 0.80`

Quality gates minimum:
- Schema funding/OI valid dan timestamp UTC monotonic
- Data setelah join >= 1000 rows
- Null ratio kolom critical (`funding_rate`, `open_interest`) <= 5%
- Median staleness:
  - funding <= 720 menit
  - open interest <= 120 menit

Output wajib L1:
- Readiness report
- Layer1 dataset
- Ablation table:
  - funding_only
  - oi_only
  - funding_and_oi

### Layer 2 — Basis

Layer 2 hanya boleh jalan jika L1 readiness PASS.

### Layer 3 — VPIN

Layer 3 bersifat optional enhancer. Hanya dipakai jika menambah kualitas dari layer sebelumnya.
Layer 3 hanya boleh jalan jika:
- Layer 2 lock VALID:
  - `configs/layer2_lock/layer2_lock.csv`
  - `configs/layer2_lock/layer2_lock.meta.json`
- Layer 2 evaluation status = PASS
- Layer 2 evaluation `research_validity = true`

---

## Overall Gate (Revised)

Lanjut build strategy hanya jika:
- [x] Test 1 PASS
- [x] Test 2/2b selesai dan keputusan domain jelas
- [ ] Baseline lock VALID
- [ ] Layer 1 readiness PASS
- [ ] Layer 2 PASS
- [ ] Layer 2 lock VALID (sebelum Layer 3)
- [ ] Layer 3 PASS atau resmi ditandai optional tanpa menurunkan performa