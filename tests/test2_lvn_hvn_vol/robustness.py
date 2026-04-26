from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test2_lvn_hvn_vol.run_test2 import run_test2  # noqa: E402


LOGGER = logging.getLogger(__name__)


def run_robustness(vp_windows: list[int] | None = None) -> pd.DataFrame:
	if vp_windows is None:
		vp_windows = [24, 48, 72]

	rows: list[dict] = []
	for vp_hours in vp_windows:
		LOGGER.info("Running robustness for vp_window_hours=%s", vp_hours)
		try:
			results = run_test2(vp_window_hours=vp_hours, save_outputs=False)
			rows.append(
				{
					"vp_hours": int(vp_hours),
					"n_lvn": int(results["samples"]["n_lvn"]),
					"n_hvn": int(results["samples"]["n_hvn"]),
					"pvalue": float(results["forward_vol_test"]["pvalue"]),
					"ratio_mean_lvn_hvn": float(results["forward_vol_test"]["ratio_lvn_hvn"]),
					"verdict": results["verdict"],
				}
			)
		except ValueError as exc:
			msg = str(exc)
			match = re.search(r"n_lvn=(\d+), n_hvn=(\d+)", msg)
			n_lvn = int(match.group(1)) if match else -1
			n_hvn = int(match.group(2)) if match else -1
			LOGGER.warning("Skipping vp_window_hours=%s due to error: %s", vp_hours, msg)
			rows.append(
				{
					"vp_hours": int(vp_hours),
					"n_lvn": n_lvn,
					"n_hvn": n_hvn,
					"pvalue": float("nan"),
					"ratio_mean_lvn_hvn": float("nan"),
					"verdict": "INSUFFICIENT_SAMPLES",
				}
			)

	summary_df = pd.DataFrame(rows).sort_values("vp_hours").reset_index(drop=True)
	out_path = PROJECT_ROOT / "results" / "test2_robustness_summary.csv"
	out_path.parent.mkdir(parents=True, exist_ok=True)
	summary_df.to_csv(out_path, index=False)
	print(f"Robustness summary saved: {out_path}")
	print(summary_df.to_string(index=False))
	return summary_df


if __name__ == "__main__":
	run_robustness()
