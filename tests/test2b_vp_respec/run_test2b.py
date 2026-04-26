from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.binance_fetch import fetch_klines  # noqa: E402
from tests.test2b_vp_respec.evaluate_spec import (  # noqa: E402
	build_dataset_for_spec,
	evaluate_spec,
)


LOGGER = logging.getLogger(__name__)

# Locked commitments
SYMBOL = "BTCUSDT"
TIMEFRAME = "15m"
START_DATE = "2021-01-01"
END_DATE = "2026-04-13"
FORWARD_BARS = 3
N_BINS = 100
MIN_SAMPLES_PER_GROUP = 500

SPECS: list[str] = ["A", "B", "C"]


def _setup_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
	)


def _spec_config(spec_name: str) -> dict[str, Any]:
	if spec_name == "A":
		return {
			"window_type": "rolling",
			"vp_window_hours": 72,
			"zone_rule": "LOW_NODE if bin_vol <= q20; HIGH_NODE if bin_vol >= q80",
		}
	if spec_name == "B":
		return {
			"window_type": "rolling",
			"vp_window_hours": 48,
			"zone_rule": "LOW_NODE if bin_vol <= q20; HIGH_NODE if bin_vol >= q80",
		}
	if spec_name == "C":
		return {
			"window_type": "weekly_anchored",
			"anchor_rule": "Weekly fixed anchor reset Monday 00:00 UTC",
			"zone_rule": "LOW_NODE if bin_vol <= q20; HIGH_NODE if bin_vol >= q80",
		}
	raise ValueError(f"Unknown spec: {spec_name}")


def _load_or_fetch_klines() -> pd.DataFrame:
	klines_dir = PROJECT_ROOT / "data" / "raw" / "klines"
	klines_dir.mkdir(parents=True, exist_ok=True)
	klines_path = klines_dir / f"{SYMBOL}_{TIMEFRAME}_{START_DATE}_{END_DATE}.csv"

	if not klines_path.exists():
		LOGGER.info("Klines file not found. Fetching %s %s %s->%s", SYMBOL, TIMEFRAME, START_DATE, END_DATE)
		fetch_klines(
			symbol=SYMBOL,
			interval=TIMEFRAME,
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


def _save_spec_boxplot(dataset_df: pd.DataFrame, spec_name: str, plot_dir: Path) -> None:
	plot_dir.mkdir(parents=True, exist_ok=True)
	low = dataset_df.loc[dataset_df["zone"] == "LOW_NODE", "forward_realized_vol"].astype(float)
	high = dataset_df.loc[dataset_df["zone"] == "HIGH_NODE", "forward_realized_vol"].astype(float)

	fig, ax = plt.subplots(figsize=(9, 6))
	if len(low) > 0 and len(high) > 0:
		ax.boxplot([low.values, high.values], tick_labels=["LOW_NODE", "HIGH_NODE"], showfliers=False)
		ax.set_ylabel("forward_realized_vol")
		ax.set_title(f"Spec {spec_name}: Forward Realized Volatility")
	else:
		ax.text(0.5, 0.5, "Insufficient LOW/HIGH data", ha="center", va="center")
		ax.set_title(f"Spec {spec_name}: Forward Realized Volatility")
		ax.set_xticks([])
		ax.set_yticks([])
	fig.tight_layout()
	fig.savefig(plot_dir / f"spec{spec_name}_boxplot_vol.png", dpi=150)
	plt.close(fig)


def _save_comparison_plots(spec_rows: list[dict[str, Any]], plot_dir: Path) -> None:
	plot_dir.mkdir(parents=True, exist_ok=True)
	df = pd.DataFrame(spec_rows).sort_values("spec_name")
	labels = df["spec_name"].tolist()

	ratio_vals = []
	for v in df["ratio_low_high"].tolist():
		if v is None or not np.isfinite(v):
			ratio_vals.append(0.0)
		else:
			ratio_vals.append(float(v))

	fig, ax = plt.subplots(figsize=(8, 5))
	bars = ax.bar(labels, ratio_vals, color="#1f77b4")
	ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
	ax.axhline(1.10, color="green", linestyle=":", linewidth=1.0)
	ax.set_title("Spec Comparison: ratio mean(LOW_NODE/HIGH_NODE)")
	ax.set_ylabel("ratio")
	for i, bar in enumerate(bars):
		v = df.iloc[i]["ratio_low_high"]
		if v is None or not np.isfinite(v):
			ax.text(bar.get_x() + bar.get_width() / 2.0, 0.01, "NA", ha="center", va="bottom", fontsize=9)
	fig.tight_layout()
	fig.savefig(plot_dir / "spec_comparison_ratio_bar.png", dpi=150)
	plt.close(fig)

	p_vals = []
	for v in df["pvalue"].tolist():
		if v is None or not np.isfinite(v):
			p_vals.append(1.0)
		else:
			p_vals.append(float(v))

	fig, ax = plt.subplots(figsize=(8, 5))
	bars = ax.bar(labels, p_vals, color="#ff7f0e")
	ax.axhline(0.05, color="red", linestyle="--", linewidth=1.0)
	ax.set_title("Spec Comparison: Mann-Whitney U p-value")
	ax.set_ylabel("p-value")
	for i, bar in enumerate(bars):
		v = df.iloc[i]["pvalue"]
		if v is None or not np.isfinite(v):
			ax.text(bar.get_x() + bar.get_width() / 2.0, 0.98, "NA", ha="center", va="top", fontsize=9)
	fig.tight_layout()
	fig.savefig(plot_dir / "spec_comparison_pvalue_bar.png", dpi=150)
	plt.close(fig)


def _global_decision(spec_rows: list[dict[str, Any]]) -> tuple[str, str, str | None]:
	pass_rows = [r for r in spec_rows if r["verdict"] == "PASS"]
	if pass_rows:
		winner = sorted(
			pass_rows,
			key=lambda x: (
				float(x["pvalue"] if x["pvalue"] is not None else 1.0),
				-float(x["ratio_low_high"] if x["ratio_low_high"] is not None else 0.0),
			),
		)[0]
		return (
			"VP layer salvageable",
			f"Proceed to Test 3 with spec winner: {winner['spec_name']}",
			winner["spec_name"],
		)

	return (
		"VP not reliable enough for primary filter",
		"Proceed with OFI-led architecture and keep VP as optional context",
		None,
	)


def run_test2b(resume: bool = False) -> dict[str, Any]:
	_setup_logging()
	klines_df = _load_or_fetch_klines()

	results_dir = PROJECT_ROOT / "results"
	plot_dir = results_dir / "test2b_plots"
	results_dir.mkdir(parents=True, exist_ok=True)
	plot_dir.mkdir(parents=True, exist_ok=True)

	spec_rows: list[dict[str, Any]] = []
	full_spec_results: list[dict[str, Any]] = []

	for spec_name in SPECS:
		dataset_path = results_dir / f"test2b_dataset_spec{spec_name}.csv"
		result_path = results_dir / f"test2b_spec{spec_name}_results.json"

		if resume and dataset_path.exists() and result_path.exists():
			LOGGER.info("Resume mode: loading existing spec %s artifacts", spec_name)
			dataset_df = pd.read_csv(dataset_path)
			with result_path.open("r", encoding="utf-8") as f:
				spec_result = json.load(f)
		else:
			LOGGER.info("Running Test2b spec %s", spec_name)
			dataset_df = build_dataset_for_spec(
				klines_df=klines_df,
				spec_name=spec_name,
				forward_bars=FORWARD_BARS,
				n_bins=N_BINS,
			)
			dataset_df.to_csv(dataset_path, index=False)

			eval_result = evaluate_spec(dataset_df=dataset_df, spec_name=spec_name)
			spec_result = {
				"test": "Test 2b — VP Re-specification",
				"date_run": datetime.now(timezone.utc).isoformat(),
				"spec_name": spec_name,
				"config": {
					"symbol": SYMBOL,
					"timeframe": TIMEFRAME,
					"start_date": START_DATE,
					"end_date": END_DATE,
					"forward_bars": FORWARD_BARS,
					"n_bins": N_BINS,
					"min_samples_per_group": MIN_SAMPLES_PER_GROUP,
					**_spec_config(spec_name),
				},
				"samples": eval_result["samples"],
				"forward_vol_test": eval_result["forward_vol_test"],
				"forward_range_diag": eval_result["forward_range_diag"],
				"verdict": eval_result["verdict"],
				"reason": eval_result["reason"],
			}
			with result_path.open("w", encoding="utf-8") as f:
				json.dump(spec_result, f, indent=2)

		_save_spec_boxplot(dataset_df=dataset_df, spec_name=spec_name, plot_dir=plot_dir)

		row = {
			"spec_name": spec_name,
			"n_low_node": int(spec_result["samples"]["n_low_node"]),
			"n_high_node": int(spec_result["samples"]["n_high_node"]),
			"n_neutral": int(spec_result["samples"]["n_neutral"]),
			"pvalue": spec_result["forward_vol_test"]["pvalue"],
			"ratio_low_high": spec_result["forward_vol_test"]["ratio_low_high"],
			"verdict": spec_result["verdict"],
			"reason": spec_result["reason"],
		}
		spec_rows.append(row)
		full_spec_results.append(spec_result)

	_save_comparison_plots(spec_rows=spec_rows, plot_dir=plot_dir)

	global_decision, next_action, winner_spec = _global_decision(spec_rows)
	summary = {
		"test": "Test 2b — VP Re-specification",
		"date_run": datetime.now(timezone.utc).isoformat(),
		"config": {
			"symbol": SYMBOL,
			"timeframe": TIMEFRAME,
			"start_date": START_DATE,
			"end_date": END_DATE,
			"forward_bars": FORWARD_BARS,
			"n_bins": N_BINS,
			"min_samples_per_group": MIN_SAMPLES_PER_GROUP,
			"alpha": 0.05,
		},
		"spec_results": spec_rows,
		"spec_winner": winner_spec,
		"global_decision": global_decision,
		"next_action": next_action,
	}

	summary_path = results_dir / "test2b_summary.json"
	with summary_path.open("w", encoding="utf-8") as f:
		json.dump(summary, f, indent=2)

	print("=== TEST 2b RESULTS — VP Re-specification ===")
	for row in spec_rows:
		p_str = "NA" if row["pvalue"] is None else f"{float(row['pvalue']):.8f}"
		r_str = "NA" if row["ratio_low_high"] is None else f"{float(row['ratio_low_high']):.4f}x"
		print(
			f"Spec {row['spec_name']}: n_low={row['n_low_node']}, n_high={row['n_high_node']}, "
			f"p={p_str}, ratio={r_str}, verdict={row['verdict']}"
		)
	print("")
	print(f"Winner spec: {winner_spec if winner_spec else 'None'}")
	print(f"Global decision: {global_decision}")
	print(f"Next action: {next_action}")
	print("Summary: results/test2b_summary.json")
	print("============================================")

	return summary


def main() -> None:
	parser = argparse.ArgumentParser(description="Run Test 2b VP re-specification")
	parser.add_argument("--resume", action="store_true", help="Reuse existing spec artifacts when available")
	args = parser.parse_args()
	run_test2b(resume=args.resume)


if __name__ == "__main__":
	main()
