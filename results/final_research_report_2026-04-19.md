# CryptoResearch Final Research Report

Date: 2026-04-19
Author: Azka + Copilot execution log
Scope: End-to-end recap of Test 1, Test 2, Test 2b, and Test 3 (Layer 1/2/3) in research mode

## 1. Executive Summary

Research cycle ini berhasil menjawab pertanyaan utama: apakah stack OFI-led dengan context layer layak diteruskan.

Final decision:
- Keep: Layer 1 x Layer 2
- Drop: Layer 3 VPIN (for this setup)

Reasoning singkat:
- Test 1 PASS kuat dan memberi fondasi OFI validity.
- Test 2 dan Test 2b gagal membuktikan VP zone sebagai primary filter.
- Test 3 Layer 1 dan Layer 2 memberi improvement yang lolos gate evaluasi.
- Test 3 Layer 3 gagal pada eval akhir walau readiness lolos.

## 2. Why These Tests Were Designed

Urutan test dirancang untuk menurunkan risiko false confidence secara bertahap.

### 2.1 Test 1 - OFI Autocorrelation

Tujuan:
- Memverifikasi apakah OFI memang punya struktur serial dependence yang signifikan.

Kenapa penting:
- Kalau OFI tidak punya autocorrelation/statistical structure, strategi berbasis OFI tidak punya dasar kuat.

Decision gate:
- PASS jika Ljung-Box p-value untuk lag 1 dan lag 2 < 0.05.

### 2.2 Test 2 - LVN vs HVN Realized Volatility

Tujuan:
- Menguji hipotesis bahwa zone volume profile (LVN/HVN) membawa perbedaan behavior volatility forward.

Kenapa penting:
- Kalau valid, VP bisa jadi filter konteks utama.
- Kalau gagal, VP tidak layak jadi komponen primary signal.

Decision gate:
- PASS jika p-value signifikan dan ratio LVN/HVN cukup kuat.

### 2.3 Test 2b - VP Re-specification

Tujuan:
- Uji ulang VP dengan variasi definisi (spec A/B/C) setelah baseline Test 2 gagal.

Kenapa penting:
- Memastikan failure Test 2 bukan sekadar karena satu definisi yang terlalu sempit.

### 2.4 Test 3 - Layered Architecture

Tujuan:
- Bangun stack bertahap di atas baseline eksternal:
  - Layer 1: funding + open interest context
  - Layer 2: basis context
  - Layer 3: VPIN context (optional enhancer)

Kenapa penting:
- Konsep utama: OFI tetap core, layer context dipakai hanya jika memberi uplift yang stabil.

## 3. Governance and Contracts Applied

Kontrak riset dikunci di awal pada COMMITMENT.md.

Key governance rules yang dijalankan:
- Pass/fail criteria tidak diubah setelah data dilihat.
- Baseline source untuk eval final harus valid (external contract).
- Baseline lock untuk Layer 1 wajib valid.
- Layer 2 lock wajib valid sebelum Layer 3 boleh jalan.
- Blocked states diperlakukan sebagai non-research-valid outcome.

Artifacts lock:
- Baseline lock (Layer 1 prerequisite):
  - configs/baseline_lock/baseline_lock.csv
  - configs/baseline_lock/baseline_lock.meta.json
- Layer 2 lock (Layer 3 prerequisite):
  - configs/layer2_lock/layer2_lock.csv
  - configs/layer2_lock/layer2_lock.meta.json

## 4. Detailed Results by Test

## 4.1 Test 1 - PASS

Primary artifact:
- results/test1_results.json

Key numbers:
- n_samples: 18,643
- ADF p-value: 0.0 (stationary)
- Ljung-Box lag 1 p-value: 8.028829113571076e-29
- Ljung-Box lag 2 p-value: 2.970144925473081e-29
- Verdict: PASS
- Next action: Proceed to Test 2

Interpretation:
- OFI menunjukkan statistical signal structure yang sangat kuat untuk lanjut ke tahap berikutnya.

## 4.2 Test 2 - FAIL

Primary artifact:
- archive/failed_runs_2026-04-16/results/test2_results.json

Key numbers:
- p-value: 0.781554498200628
- mean_lvn: 0.0021008320683126363
- mean_hvn: 0.002266860994313825
- ratio_lvn_hvn: 0.926758223632744
- Verdict: FAIL

Interpretation:
- Tidak ada bukti statistik bahwa klasifikasi VP baseline memberi edge seperti yang diharapkan.

## 4.3 Test 2b - No Winner (A/B/C)

Primary artifact:
- archive/failed_runs_2026-04-16/results/test2b_summary.json

Spec outcome:
- Spec A: INSUFFICIENT_SAMPLES
- Spec B: INSUFFICIENT_SAMPLES
- Spec C: BORDERLINE (p-value signifikan, ratio hanya 1.0046)

Global decision from artifact:
- VP not reliable enough for primary filter

Interpretation:
- VP tidak dibuang total, tapi dideprioritize dari primary filter menjadi optional context.

## 4.4 Test 3 Layer 1 - PASS

Primary artifacts:
- results/test3_layer1_readiness.json
- results/test3_layer1_eval_true.json

Readiness:
- status: READY_FOR_LAYER1_EVAL
- quality gates: PASS

Eval (baseline vs candidate Layer 1):
- status: PASS
- research_validity: true
- delta net_pnl: +87,402.75
- delta expectancy_per_trade: +0.9000386160
- delta max_drawdown_pct: -73.7553096267
- delta trade_drop_pct: 0.0

Interpretation:
- Layer 1 memberi improvement yang cukup untuk lanjut ke Layer 2.

## 4.5 Test 3 Layer 2 - PASS

Primary artifacts:
- results/test3_layer2_readiness.json
- results/test3_layer2_eval_true.json
- configs/layer2_lock/layer2_lock.meta.json

Readiness:
- status: READY_FOR_LAYER2_EVAL
- quality gates: PASS

Eval (Layer 1 only vs Layer 1 x Layer 2):
- status: PASS
- research_validity: true
- delta net_pnl: +76,450.72499999948
- delta expectancy_per_trade: +0.7872590361
- delta max_drawdown_pct: -56.6133753084
- delta sharpe: +0.1617890326
- delta trade_drop_pct: 0.0

Lock status:
- lock_id: layer2_full_horizon_2026_04_19
- locked: true
- eval_status: PASS
- research_validity: true

Interpretation:
- Layer 2 terbukti menambah kualitas stack dan layak dipertahankan.

## 4.6 Test 3 Layer 3 (VPIN) - FAIL

Primary artifacts:
- results/test3_layer3_readiness.json
- results/test3_layer3_eval_true.json

Readiness:
- status: READY_FOR_LAYER3_EVAL
- quality gates: PASS

Eval (Layer 1 x Layer 2 vs Layer 1 x Layer 2 x Layer 3):
- status: FAIL
- research_validity: true
- delta net_pnl: -46,371.15624999998
- delta expectancy_per_trade: -0.4775116492
- delta max_drawdown_pct: +28.2065764799
- delta sharpe: -1.0060547386
- delta trade_drop_pct: 0.0
- next_action: Drop Layer 3

Interpretation:
- Walau readiness bagus, kontribusi Layer 3 menurunkan kualitas performa akhir.

## 5. What Succeeded

1. Test 1 memvalidasi fondasi OFI secara statistik.
2. Governance contract berhasil ditegakkan pada evaluasi final.
3. Layer 1 dan Layer 2 berhasil lolos readiness dan eval final.
4. Layer 2 berhasil di-freeze dengan lock artifact yang valid.
5. Pemisahan research-valid vs blocked/non-valid berjalan jelas.

## 6. What Failed

1. Test 2 baseline VP gagal memberikan edge yang signifikan.
2. Test 2b tidak menghasilkan spesifikasi VP yang cukup kuat sebagai winner.
3. Layer 3 VPIN gagal pada eval final meskipun readiness lolos.

## 7. Important Technical Incidents and Resolutions

1. Binance endpoint access constraints
- API behavior sempat terpengaruh lingkungan jaringan.
- Pipeline fetch memakai fallback archive agar data retrieval tetap berjalan.

2. Spot archive timestamp precision drift
- Ditemukan variasi precision timestamp (ms/us/ns) lintas periode.
- Parser/filter dinormalisasi ke epoch-ms sehingga full-horizon spot ingestion berhasil.

3. Layer quality false-pass risk control
- Risiko stale join ditutup dengan tolerance-based merge handling dan quality gate yang ketat.

4. Governance hardening
- External baseline contract untuk final eval diterapkan.
- Layer 2 lock dijadikan hard prerequisite sebelum Layer 3.

## 8. Final Research Decision (This Cycle)

Final stack recommendation:
- Use Layer 1 x Layer 2
- Do not promote Layer 3 VPIN for current setup

Rationale:
- Layer 1 and Layer 2 both PASS with research-valid outputs and stable gate checks.
- Layer 3 introduces performance deterioration on final eval.
- User preference to avoid retune-heavy path is aligned with anti-overfit discipline.

## 9. Recommended Next Steps

Karena ini fase research (bukan model production yet), next step yang paling rasional:

1. Finalize documentation state
- Mark Layer 3 as optional but rejected for this cycle.
- Keep Layer 1 x Layer 2 as official research stack.

2. Freeze and preserve evidence
- Keep all PASS/FAIL artifacts as immutable evidence for this cycle.
- Keep layer2_lock as active prerequisite contract for any future extension.

3. Prepare handoff package for separate serious-model pipeline
- Baseline external source path
- Layer 1/2 multipliers and configs
- Locked artifacts and their hashes

4. Do not retune VPIN in this branch unless objective changes
- If objective later changes to VPIN RnD, run in separate branch/repo scope with explicit anti-overfit protocol.

## 10. Artifact Index (Primary)

Core decisions and results:
- COMMITMENT.md
- results/test1_results.json
- archive/failed_runs_2026-04-16/results/test2_results.json
- archive/failed_runs_2026-04-16/results/test2b_summary.json
- results/test3_layer1_readiness.json
- results/test3_layer1_eval_true.json
- results/test3_layer2_readiness.json
- results/test3_layer2_eval_true.json
- results/test3_layer3_readiness.json
- results/test3_layer3_eval_true.json

Locks:
- configs/baseline_lock/baseline_lock.csv
- configs/baseline_lock/baseline_lock.meta.json
- configs/layer2_lock/layer2_lock.csv
- configs/layer2_lock/layer2_lock.meta.json

Summary markdown outputs:
- results/test3_layer1_eval_true_summary.md
- results/test3_layer2_eval_true_summary.md
- results/test3_layer3_eval_true_summary.md

---

End of report.
