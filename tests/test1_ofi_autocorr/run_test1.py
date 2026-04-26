from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.binance_fetch import fetch_aggtrades, fetch_klines  # noqa: E402
from tests.test1_ofi_autocorr.compute_ofi import (  # noqa: E402
	compute_ofi_windows,
	load_aggtrades,
	save_ofi_series,
	validate_ofi_series,
)


LOGGER = logging.getLogger(__name__)

# Locked constants from COMMITMENT.md
SYMBOL = "BTCUSDT"
TIMEFRAME = "15min"
START_DATE = "2025-10-01"
END_DATE = "2026-04-13"
MIN_SAMPLES = 5000
LAGS_TO_TEST = [1, 2, 3, 5, 10]

PASS_PVALUE_LAG1 = 0.05
PASS_PVALUE_LAG2 = 0.05


def _setup_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
	)


def _iter_days(start_date: str, end_date: str) -> list[str]:
	start = datetime.strptime(start_date, "%Y-%m-%d").date()
	end = datetime.strptime(end_date, "%Y-%m-%d").date()
	if start > end:
		raise ValueError("start_date must be <= end_date")
	return [d.date().isoformat() for d in pd.date_range(start, end, freq="D")]


def _compute_ofi_series_by_day(aggtrades_dir: Path) -> pd.Series:
	ofi_parts: list[pd.Series] = []
	for day_str in _iter_days(START_DATE, END_DATE):
		try:
			day_trades = load_aggtrades(aggtrades_dir, day_str, day_str)
		except ValueError:
			LOGGER.warning("No aggTrades file/data for %s, skipping day.", day_str)
			continue

		day_ofi = compute_ofi_windows(day_trades, window=TIMEFRAME)
		if day_ofi.empty:
			LOGGER.warning("OFI empty for %s, skipping day.", day_str)
			continue

		ofi_parts.append(day_ofi)

	if not ofi_parts:
		raise ValueError("No OFI values computed from daily aggTrades files")

	ofi_series = pd.concat(ofi_parts).sort_index()
	ofi_series = ofi_series[~ofi_series.index.duplicated(keep="first")]
	return ofi_series


def _drop_extreme_runs(ofi_series: pd.Series, run_length_threshold: int = 5) -> pd.Series:
	rounded = ofi_series.round(12)
	extreme_mask = rounded.isin([-1.0, 1.0])
	run_id = (extreme_mask != extreme_mask.shift(fill_value=False)).cumsum()
	run_sizes = extreme_mask.groupby(run_id).transform("sum")
	drop_mask = extreme_mask & (run_sizes > run_length_threshold)

	dropped = int(drop_mask.sum())
	if dropped > 0:
		LOGGER.warning(
			"Dropping %s anomalous OFI samples from long +/-1.0 runs.",
			f"{dropped:,}",
		)
	return ofi_series[~drop_mask]


def _check_stationarity(ofi_series: pd.Series, alpha: float = 0.05) -> dict[str, float | bool]:
	adf_stat, pvalue, _, _, _, _ = adfuller(ofi_series)
	is_stationary = pvalue < alpha
	return {
		"adf_stat": float(adf_stat),
		"pvalue": float(pvalue),
		"alpha": float(alpha),
		"is_stationary": bool(is_stationary),
	}


def _save_plots(ofi_series: pd.Series, plot_dir: Path) -> None:
	plot_dir.mkdir(parents=True, exist_ok=True)

	fig, ax = plt.subplots(figsize=(10, 6))
	plot_acf(ofi_series, lags=20, ax=ax)
	ax.axhline(0.0, color="black", linewidth=1.0)
	ax.set_title("OFI Autocorrelation Function — BTCUSDT 15m")
	fig.tight_layout()
	fig.savefig(plot_dir / "acf.png", dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots(figsize=(10, 6))
	ax.hist(ofi_series, bins=100, edgecolor="black")
	ax.axvline(0.0, color="red", linewidth=1.2)
	ax.set_title("OFI Distribution — BTCUSDT 15m")
	ax.set_xlabel("OFI")
	ax.set_ylabel("Frequency")
	stats_text = (
		f"Mean: {ofi_series.mean():.4f}\\n"
		f"Std: {ofi_series.std():.4f}\\n"
		f"Skew: {ofi_series.skew():.4f}"
	)
	ax.text(
		0.02,
		0.98,
		stats_text,
		transform=ax.transAxes,
		va="top",
		ha="left",
		bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
	)
	fig.tight_layout()
	fig.savefig(plot_dir / "ofi_distribution.png", dpi=150)
	plt.close(fig)

	sample_points = 30 * 24 * 4
	tail_series = ofi_series.tail(sample_points)
	fig, ax = plt.subplots(figsize=(14, 6))
	ax.plot(tail_series.index, tail_series.values, color="black", linewidth=0.8)
	ax.fill_between(
		tail_series.index,
		0,
		tail_series.values,
		where=tail_series.values >= 0,
		color="green",
		alpha=0.35,
		interpolate=True,
	)
	ax.fill_between(
		tail_series.index,
		0,
		tail_series.values,
		where=tail_series.values < 0,
		color="red",
		alpha=0.35,
		interpolate=True,
	)
	ax.axhline(0.0, color="black", linewidth=1.0)
	ax.set_title("OFI Time Series — Last 30 Days")
	ax.set_ylabel("OFI")
	fig.autofmt_xdate()
	fig.tight_layout()
	fig.savefig(plot_dir / "ofi_timeseries.png", dpi=150)
	plt.close(fig)


def run_test1() -> None:
	_setup_logging()

	aggtrades_dir = PROJECT_ROOT / "data" / "raw" / "aggtrades"
	aggtrades_dir.mkdir(parents=True, exist_ok=True)

	existing_daily_files = list(aggtrades_dir.glob(f"{SYMBOL}_aggtrades_*.csv"))
	LOGGER.info(
		"Ensuring aggTrades coverage for %s->%s (%s cached daily files found).",
		START_DATE,
		END_DATE,
		len(existing_daily_files),
	)
	fetch_aggtrades(
		symbol=SYMBOL,
		start_date=START_DATE,
		end_date=END_DATE,
		save_dir=aggtrades_dir,
	)

	ofi_series = _compute_ofi_series_by_day(aggtrades_dir)
	validate_ofi_series(ofi_series, min_samples=MIN_SAMPLES)

	ofi_save_path = (
		PROJECT_ROOT / "data" / "raw" / f"ofi_{TIMEFRAME}_{START_DATE}_{END_DATE}.csv"
	)
	save_ofi_series(ofi_series, ofi_save_path)

	ofi_for_test = _drop_extreme_runs(ofi_series).dropna()
	stationarity = _check_stationarity(ofi_for_test)
	LOGGER.info(
		"ADF stationarity check: stat=%.4f p=%.6f stationary=%s",
		stationarity["adf_stat"],
		stationarity["pvalue"],
		stationarity["is_stationary"],
	)
	if not stationarity["is_stationary"]:
		raise ValueError("OFI series is not stationary (ADF p-value >= 0.05)")

	lb_results = acorr_ljungbox(ofi_for_test, lags=LAGS_TO_TEST, return_df=True)

	pvalue_lag1 = float(lb_results.loc[1, "lb_pvalue"])
	pvalue_lag2 = float(lb_results.loc[2, "lb_pvalue"])

	pass_lag1 = pvalue_lag1 < PASS_PVALUE_LAG1
	pass_lag2 = pvalue_lag2 < PASS_PVALUE_LAG2

	if pass_lag1 and pass_lag2:
		verdict = "PASS"
	elif pass_lag1 or pass_lag2:
		verdict = "BORDERLINE"
	else:
		verdict = "FAIL"

	plot_dir = PROJECT_ROOT / "results" / "test1_plots"
	_save_plots(ofi_for_test, plot_dir)

	results = {
		"test": "Test 1 — OFI Autocorrelation",
		"date_run": datetime.now(timezone.utc).isoformat(),
		"config": {
			"symbol": SYMBOL,
			"timeframe": TIMEFRAME,
			"start_date": START_DATE,
			"end_date": END_DATE,
			"n_samples": len(ofi_series),
			"n_samples_after_cleaning": len(ofi_for_test),
		},
		"stationarity": stationarity,
		"ljung_box": {
			str(lag): {
				"statistic": float(lb_results.loc[lag, "lb_stat"]),
				"pvalue": float(lb_results.loc[lag, "lb_pvalue"]),
			}
			for lag in LAGS_TO_TEST
		},
		"ofi_stats": {
			"mean": float(ofi_series.mean()),
			"std": float(ofi_series.std()),
			"min": float(ofi_series.min()),
			"max": float(ofi_series.max()),
			"skewness": float(ofi_series.skew()),
		},
		"verdict": verdict,
		"pass_criteria": {
			"lag1_pvalue_threshold": PASS_PVALUE_LAG1,
			"lag2_pvalue_threshold": PASS_PVALUE_LAG2,
			"lag1_actual_pvalue": pvalue_lag1,
			"lag2_actual_pvalue": pvalue_lag2,
			"lag1_pass": bool(pass_lag1),
			"lag2_pass": bool(pass_lag2),
		},
		"next_action": (
			"Proceed to Test 2"
			if verdict == "PASS"
			else "Try 30m and 1h windows before concluding OFI not viable"
			if verdict in ["FAIL", "BORDERLINE"]
			else "Unknown"
		),
	}

	results_dir = PROJECT_ROOT / "results"
	results_dir.mkdir(parents=True, exist_ok=True)
	results_path = results_dir / "test1_results.json"
	with results_path.open("w", encoding="utf-8") as f:
		json.dump(results, f, indent=2)

	print("=== TEST 1 RESULTS — OFI Autocorrelation ===")
	print(f"Symbol:     {SYMBOL} perp 15m")
	print(f"Period:     {START_DATE} → {END_DATE}")
	print(f"Samples:    {len(ofi_series):,} windows")
	print("")
	print("Ljung-Box Test:")
	for lag in LAGS_TO_TEST:
		stat = float(lb_results.loc[lag, "lb_stat"])
		pval = float(lb_results.loc[lag, "lb_pvalue"])
		if lag in (1, 2):
			status = "PASS" if pval < 0.05 else "FAIL"
			print(f"  Lag {lag}:  stat={stat:8.2f}  p={pval:.6f}  → {status}")
		else:
			print(f"  Lag {lag}:  stat={stat:8.2f}  p={pval:.6f}")

	print("")
	print("OFI Stats:")
	print(f"  Mean:     {ofi_series.mean():.6f}")
	print(f"  Std:      {ofi_series.std():.6f}")
	print(f"  Skewness: {ofi_series.skew():.6f}")
	print("")
	print(f"Verdict: {verdict}")
	print(f"Next: {results['next_action']}")
	print("")
	print(f"Results saved: {results_path}")
	print(f"Plots saved:   {plot_dir}")
	print("==========================================")


if __name__ == "__main__":
	run_test1()
