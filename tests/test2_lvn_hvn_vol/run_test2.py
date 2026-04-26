from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.binance_fetch import fetch_klines  # noqa: E402
from tests.test2_lvn_hvn_vol.compute_vp import build_test2_dataset  # noqa: E402


LOGGER = logging.getLogger(__name__)

# Locked commitments
SYMBOL = "BTCUSDT"
START_DATE = "2021-01-01"
END_DATE = "2026-04-13"
KLINES_INTERVAL = "15m"
VP_WINDOW_HOURS = 72
FORWARD_BARS = 3
N_BINS = 100
LVN_MULT = 0.3
HVN_MULT = 1.0
MIN_SAMPLES_PER_ZONE = 200

PASS_PVALUE = 0.05
PASS_RATIO = 1.2
FAIL_RATIO = 1.1


def _setup_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
	)


def _load_or_fetch_klines() -> pd.DataFrame:
	klines_dir = PROJECT_ROOT / "data" / "raw" / "klines"
	klines_dir.mkdir(parents=True, exist_ok=True)
	klines_path = klines_dir / f"{SYMBOL}_{KLINES_INTERVAL}_{START_DATE}_{END_DATE}.csv"

	if not klines_path.exists():
		LOGGER.info("Klines file not found. Fetching %s %s %s->%s", SYMBOL, KLINES_INTERVAL, START_DATE, END_DATE)
		fetch_klines(
			symbol=SYMBOL,
			interval=KLINES_INTERVAL,
			start_date=START_DATE,
			end_date=END_DATE,
			save_path=klines_path,
		)
	else:
		LOGGER.info("Using cached klines: %s", klines_path)

	if not klines_path.exists():
		raise FileNotFoundError(f"Klines file does not exist after fetch: {klines_path}")

	df = pd.read_csv(klines_path)
	required_cols = {
		"timestamp",
		"open",
		"high",
		"low",
		"close",
		"volume",
		"quote_volume",
		"trade_count",
	}
	missing = required_cols.difference(df.columns)
	if missing:
		raise ValueError(f"Klines CSV missing columns: {sorted(missing)}")

	df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
	df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
	LOGGER.info("Loaded klines rows: %s", f"{len(df):,}")
	return df


def _mean_ratio(numerator: float, denominator: float) -> float:
	if denominator == 0:
		return float("inf")
	return float(numerator / denominator)


def _assign_verdict(pvalue: float, mean_lvn: float, mean_hvn: float, ratio: float) -> str:
	if pvalue < PASS_PVALUE and mean_lvn > mean_hvn and ratio > PASS_RATIO:
		return "PASS"
	if pvalue > PASS_PVALUE or ratio < FAIL_RATIO:
		return "FAIL"
	return "BORDERLINE"


def _save_plots(dataset: pd.DataFrame, plot_dir: Path) -> None:
	plot_dir.mkdir(parents=True, exist_ok=True)

	lvn = dataset.loc[dataset["zone"] == "LVN", "forward_realized_vol"].astype(float)
	hvn = dataset.loc[dataset["zone"] == "HVN", "forward_realized_vol"].astype(float)
	lvn_range = dataset.loc[dataset["zone"] == "LVN", "forward_range"].astype(float)
	hvn_range = dataset.loc[dataset["zone"] == "HVN", "forward_range"].astype(float)

	fig, ax = plt.subplots(figsize=(9, 6))
	ax.boxplot([lvn.values, hvn.values], tick_labels=["LVN", "HVN"], showfliers=False)
	ax.set_title("Forward Realized Volatility by Zone")
	ax.set_ylabel("forward_realized_vol")
	fig.tight_layout()
	fig.savefig(plot_dir / "forward_vol_boxplot.png", dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots(figsize=(9, 6))
	ax.boxplot([lvn_range.values, hvn_range.values], tick_labels=["LVN", "HVN"], showfliers=False)
	ax.set_title("Forward Range by Zone")
	ax.set_ylabel("forward_range")
	fig.tight_layout()
	fig.savefig(plot_dir / "forward_range_boxplot.png", dpi=150)
	plt.close(fig)

	counts = dataset["zone"].value_counts().reindex(["LVN", "HVN", "NEUTRAL"], fill_value=0)
	fig, ax = plt.subplots(figsize=(8, 5))
	ax.bar(counts.index.tolist(), counts.values.tolist(), color=["#d95f02", "#1b9e77", "#7570b3"])
	ax.set_title("Zone Counts")
	ax.set_ylabel("count")
	fig.tight_layout()
	fig.savefig(plot_dir / "zone_count_bar.png", dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots(figsize=(9, 6))
	ax.hist(lvn.values, bins=80, alpha=0.6, label="LVN", density=True)
	ax.hist(hvn.values, bins=80, alpha=0.6, label="HVN", density=True)
	mean_lvn = float(lvn.mean())
	mean_hvn = float(hvn.mean())
	ratio = _mean_ratio(mean_lvn, mean_hvn)
	ax.axvline(mean_lvn, color="#d95f02", linestyle="--", linewidth=1.4)
	ax.axvline(mean_hvn, color="#1b9e77", linestyle="--", linewidth=1.4)
	ax.set_title(f"LVN vs HVN Forward Vol Distribution | mean ratio={ratio:.3f}x")
	ax.set_xlabel("forward_realized_vol")
	ax.legend()
	fig.tight_layout()
	fig.savefig(plot_dir / "lvn_hvn_ratio_hist.png", dpi=150)
	plt.close(fig)


def _next_action(verdict: str) -> str:
	if verdict == "PASS":
		return "Proceed to Test 3"
	if verdict == "BORDERLINE":
		return "Run robustness"
	return "Rethink VP logic"


def run_test2(
	vp_window_hours: int = VP_WINDOW_HOURS,
	n_bins: int = N_BINS,
	forward_bars: int = FORWARD_BARS,
	save_outputs: bool = True,
) -> dict:
	_setup_logging()

	klines_df = _load_or_fetch_klines()	
	dataset = build_test2_dataset(
		klines_df=klines_df,
		vp_hours=vp_window_hours,
		n_bins=n_bins,
		forward_bars=forward_bars,
	)

	if dataset.empty:
		raise ValueError("Test2 dataset is empty")

	n_total = int(len(dataset))
	n_lvn = int((dataset["zone"] == "LVN").sum())
	n_hvn = int((dataset["zone"] == "HVN").sum())
	n_neutral = int((dataset["zone"] == "NEUTRAL").sum())

	main_df = dataset[dataset["zone"].isin(["LVN", "HVN"])].copy()
	lvn_vol = main_df.loc[main_df["zone"] == "LVN", "forward_realized_vol"].astype(float)
	hvn_vol = main_df.loc[main_df["zone"] == "HVN", "forward_realized_vol"].astype(float)
	lvn_range = main_df.loc[main_df["zone"] == "LVN", "forward_range"].astype(float)
	hvn_range = main_df.loc[main_df["zone"] == "HVN", "forward_range"].astype(float)

	if len(lvn_vol) < MIN_SAMPLES_PER_ZONE or len(hvn_vol) < MIN_SAMPLES_PER_ZONE:
		raise ValueError(
			f"Insufficient samples per zone: n_lvn={len(lvn_vol)}, n_hvn={len(hvn_vol)}, required>={MIN_SAMPLES_PER_ZONE}"
		)

	u_stat_vol, pvalue_vol = mannwhitneyu(lvn_vol, hvn_vol, alternative="greater")
	u_stat_range, pvalue_range = mannwhitneyu(lvn_range, hvn_range, alternative="greater")

	mean_lvn_vol = float(lvn_vol.mean())
	mean_hvn_vol = float(hvn_vol.mean())
	median_lvn_vol = float(lvn_vol.median())
	median_hvn_vol = float(hvn_vol.median())
	ratio_vol = _mean_ratio(mean_lvn_vol, mean_hvn_vol)

	mean_lvn_range = float(lvn_range.mean())
	mean_hvn_range = float(hvn_range.mean())
	median_lvn_range = float(lvn_range.median())
	median_hvn_range = float(hvn_range.median())
	ratio_range = _mean_ratio(mean_lvn_range, mean_hvn_range)

	verdict = _assign_verdict(
		pvalue=float(pvalue_vol),
		mean_lvn=mean_lvn_vol,
		mean_hvn=mean_hvn_vol,
		ratio=ratio_vol,
	)

	results = {
		"test": "Test 2 — LVN vs HVN Realized Volatility",
		"date_run": datetime.now(timezone.utc).isoformat(),
		"config": {
			"symbol": SYMBOL,
			"timeframe": KLINES_INTERVAL,
			"start_date": START_DATE,
			"end_date": END_DATE,
			"vp_window_hours": vp_window_hours,
			"n_bins": n_bins,
			"forward_bars": forward_bars,
			"lvn_threshold_rule": "bin_vol < 0.3 * median_bin_vol",
			"hvn_threshold_rule": "bin_vol > 1.0 * median_bin_vol",
		},
		"samples": {
			"n_total": n_total,
			"n_lvn": n_lvn,
			"n_hvn": n_hvn,
			"n_neutral": n_neutral,
		},
		"forward_vol_test": {
			"u_stat": float(u_stat_vol),
			"pvalue": float(pvalue_vol),
			"mean_lvn": mean_lvn_vol,
			"mean_hvn": mean_hvn_vol,
			"median_lvn": median_lvn_vol,
			"median_hvn": median_hvn_vol,
			"ratio_lvn_hvn": ratio_vol,
		},
		"forward_range_diag": {
			"u_stat": float(u_stat_range),
			"pvalue": float(pvalue_range),
			"mean_lvn": mean_lvn_range,
			"mean_hvn": mean_hvn_range,
			"median_lvn": median_lvn_range,
			"median_hvn": median_hvn_range,
			"ratio_lvn_hvn": ratio_range,
		},
		"verdict": verdict,
		"next_action": _next_action(verdict),
	}

	results_dir = PROJECT_ROOT / "results"
	plots_dir = results_dir / "test2_plots"
	results_dir.mkdir(parents=True, exist_ok=True)

	if save_outputs:
		dataset_path = results_dir / "test2_dataset.csv"
		results_path = results_dir / "test2_results.json"
		dataset.to_csv(dataset_path, index=False)
		with results_path.open("w", encoding="utf-8") as f:
			json.dump(results, f, indent=2)
		_save_plots(dataset=dataset, plot_dir=plots_dir)

	print("=== TEST 2 RESULTS — LVN vs HVN Realized Volatility ===")
	print(f"Symbol:     {SYMBOL} perp {KLINES_INTERVAL}")
	print(f"Period:     {START_DATE} -> {END_DATE}")
	print(f"Samples:    total={n_total:,} | LVN={n_lvn:,} | HVN={n_hvn:,} | NEUTRAL={n_neutral:,}")
	print("")
	print("Forward Vol (Mann-Whitney U, alternative=LVN>HVN):")
	print(f"  U stat:   {float(u_stat_vol):.4f}")
	print(f"  p-value:  {float(pvalue_vol):.8f}")
	print(f"  Mean LVN: {mean_lvn_vol:.8f}")
	print(f"  Mean HVN: {mean_hvn_vol:.8f}")
	print(f"  Ratio:    {ratio_vol:.4f}x")
	print("")
	print("Forward Range (diagnostic):")
	print(f"  U stat:   {float(u_stat_range):.4f}")
	print(f"  p-value:  {float(pvalue_range):.8f}")
	print(f"  Mean LVN: {mean_lvn_range:.8f}")
	print(f"  Mean HVN: {mean_hvn_range:.8f}")
	print(f"  Ratio:    {ratio_range:.4f}x")
	print("")
	print(f"Verdict:    {verdict}")
	print(f"Next:       {results['next_action']}")
	print("Results:    results/test2_results.json")
	print("Dataset:    results/test2_dataset.csv")
	print("Plots:      results/test2_plots/")
	print("========================================================")

	return results


if __name__ == "__main__":
	run_test2()
