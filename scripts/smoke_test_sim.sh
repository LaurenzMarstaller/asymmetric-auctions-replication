#!/usr/bin/env bash
set -euo pipefail
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/heterogeneous-auctions-pycache}"
export PYTHONDONTWRITEBYTECODE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/outputs/smoke_test"
ANALYSIS_DIR="$OUT_DIR/analysis"
SIM_CSV_DIR="$ANALYSIS_DIR/simulation_csvs"
COUNTERFACTUAL_DIR="$ANALYSIS_DIR/counterfactuals"
DENSITY_PLOTS_DIR="$ANALYSIS_DIR/density_plots"
MSE_PSEUDOVAL_PLOTS_DIR="$ANALYSIS_DIR/MSE_pseudoval_plots"
MSE_BANDWIDTH_PLOTS_DIR="$ANALYSIS_DIR/MSE_bandwidth_plots"

cleanup_smoke_outputs() {
  rm -rf "$OUT_DIR"
}

rm -rf "$OUT_DIR"
trap cleanup_smoke_outputs EXIT

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "No python interpreter found (expected .venv/bin/python, python3, or python)." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
mkdir -p "$ANALYSIS_DIR"
mkdir -p "$SIM_CSV_DIR" "$COUNTERFACTUAL_DIR" "$DENSITY_PLOTS_DIR" "$MSE_PSEUDOVAL_PLOTS_DIR" "$MSE_BANDWIDTH_PLOTS_DIR"
rm -f \
  "$OUT_DIR/index.html" \
  "$OUT_DIR"/estimator_monte_carlo_density_curves_n*.csv \
  "$OUT_DIR"/*.png \
  "$SIM_CSV_DIR"/bandwidth_study_*.csv \
  "$SIM_CSV_DIR"/summary_metrics.csv \
  "$SIM_CSV_DIR"/pointwise_metrics.csv \
  "$SIM_CSV_DIR"/density_metrics.csv \
  "$COUNTERFACTUAL_DIR"/*.csv \
  "$COUNTERFACTUAL_DIR"/*.png \
  "$DENSITY_PLOTS_DIR"/*.png \
  "$MSE_PSEUDOVAL_PLOTS_DIR"/*.png \
  "$MSE_BANDWIDTH_PLOTS_DIR"/*.png

cd "$ROOT_DIR/simulation"
MPLBACKEND="Agg" \
MPLCONFIGDIR="/tmp/mplcache" \
XDG_CACHE_HOME="/tmp/fccache" \
"$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import json
import os
from dataclasses import replace
from pathlib import Path
import sys

# Test-only execution uses the same 16 density settings as the paper.
for key in list(os.environ):
    if key.startswith("AUCTIONS_"):
        del os.environ[key]

notebook_path = Path("simulation.ipynb")
smoke_output_dir = Path(sys.argv[1]).resolve()
nb = json.loads(notebook_path.read_text(encoding="utf-8"))
code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
if not code_cells:
    raise RuntimeError("simulation.ipynb has no code cells to execute.")

# Execute all code cells up to and including the final analysis/plotting cell.
target_idx = None
preferred_ids = (
    "counterfactual-plots",
    "plot-estimator-monte-carlo-density",
    "plot-pointwise-metrics",
)
for preferred_id in preferred_ids:
    for idx, cell in enumerate(code_cells):
        if cell.get("id") == preferred_id:
            target_idx = idx
            break
    if target_idx is not None:
        break
if target_idx is None:
    for idx, cell in enumerate(code_cells):
        if cell.get("id") == "estimator-monte-carlo" or "Estimator Monte Carlo run" in "".join(cell.get("source", [])):
            target_idx = idx
            break
if target_idx is None:
    target_idx = len(code_cells) - 1

exec_globals = {"__name__": "__main__"}
baseline_snapshots = {}
for idx in range(target_idx + 1):
    cell = code_cells[idx]
    cell_source = "".join(cell.get("source", []))
    exec(cell_source, exec_globals)
    if cell.get("id") == "config-parameters":
        # Keep test-only settings out of the researcher-facing notebook.
        exec_globals.update(
            {
                "N_SIMS": 4,
                "N_JOBS": 1,
                "PROGRESS_EVERY": 1,
                "GRID_SIZE": 80,
                "OUTPUT_DIR": smoke_output_dir,
                "RUN_ID": "smoke-test",
                "RUN_ROOT": smoke_output_dir,
                "RAW_BATCH_ROOT": smoke_output_dir / "raw_batches",
                "ANALYSIS_ROOT": smoke_output_dir / "analysis",
                "EXECUTION_STAGE": "all",
                "CDF_STUDY_CONFIG": replace(exec_globals["CDF_STUDY_CONFIG"],
                    n_sims=4, l_values=(500,), seed_start=1, density_grid_size=1000),
                "CDF_STUDY_DIR": smoke_output_dir / "analysis" / "counterfactuals" / "cdf_study",
            }
        )
    if cell.get("id") == "estimator-monte-carlo":
        csv_dir = exec_globals["ANALYSIS_ROOT"] / "simulation_csvs"
        baseline_snapshots = {
            name: (csv_dir / name).read_bytes()
            for name in ("summary_metrics.csv", "pointwise_metrics.csv", "density_metrics.csv")
        }

csv_dir = exec_globals["ANALYSIS_ROOT"] / "simulation_csvs"
for name, original_payload in baseline_snapshots.items():
    if (csv_dir / name).read_bytes() != original_payload:
        raise RuntimeError(f"Counterfactual cell modified baseline table: {name}")
PY

"$PYTHON_BIN" "$ROOT_DIR/scripts/build_viewer_manifest.py" "$ANALYSIS_DIR"

ALL_SCENARIO="homo_all"

EXPECTED="$DENSITY_PLOTS_DIR/density_${ALL_SCENARIO}_L100_bw1.png"
if [[ ! -f "$EXPECTED" ]]; then
  echo "Smoke test failed: notebook run did not produce expected plot $EXPECTED" >&2
  exit 1
fi

EXPECTED_SUMMARY="$SIM_CSV_DIR/summary_metrics.csv"
if [[ ! -f "$EXPECTED_SUMMARY" ]]; then
  echo "Smoke test failed: notebook run did not produce expected CSV $EXPECTED_SUMMARY" >&2
  exit 1
fi

EXPECTED_POINTWISE="$MSE_PSEUDOVAL_PLOTS_DIR/pointwise_mse_${ALL_SCENARIO}_L100_bw1.png"
if [[ ! -f "$EXPECTED_POINTWISE" ]]; then
  echo "Smoke test failed: notebook run did not produce expected plot $EXPECTED_POINTWISE" >&2
  exit 1
fi

EXPECTED_WEIGHTED="$MSE_BANDWIDTH_PLOTS_DIR/weighted_mse_by_bandwidth_${ALL_SCENARIO}.png"
if [[ ! -f "$EXPECTED_WEIGHTED" ]]; then
  echo "Smoke test failed: notebook run did not produce expected plot $EXPECTED_WEIGHTED" >&2
  exit 1
fi

EXPECTED_MSE_BW="$MSE_PSEUDOVAL_PLOTS_DIR/pointwise_mse_by_bandwidth_${ALL_SCENARIO}_L100.png"
if [[ ! -f "$EXPECTED_MSE_BW" ]]; then
  echo "Smoke test failed: notebook run did not produce expected plot $EXPECTED_MSE_BW" >&2
  exit 1
fi

EXPECTED_CF="$COUNTERFACTUAL_DIR/cdf_study/counterfactual_five_methods_paper.png"
if [[ ! -f "$EXPECTED_CF" ]]; then
  echo "Smoke test failed: notebook run did not produce expected counterfactual plot $EXPECTED_CF" >&2
  exit 1
fi

"$PYTHON_BIN" - "$COUNTERFACTUAL_DIR/cdf_study/counterfactual_estimates.csv" <<'PY'
import csv
import math
from pathlib import Path
import sys

from heterogeneous_auctions.simulation.cdf_counterfactuals import CDF_METHODS

figure_dir = Path(sys.argv[1]).parent
figure_names = {path.name for suffix in ("pdf", "png")
                for path in figure_dir.glob(f"counterfactual_five_methods*.{suffix}")}
if figure_names != {"counterfactual_five_methods_paper.pdf", "counterfactual_five_methods_paper.png"}:
    raise RuntimeError("The regular notebook must publish exactly one CDF figure in PDF/PNG form, without overview or comparison variants.")

with open(sys.argv[1]) as handle:
    rows = list(csv.DictReader(handle))
if len(rows) != 4 or {int(row["seed"]) for row in rows} != {1, 2, 3, 4}:
    raise RuntimeError("Smoke test must retain one row for each of four attempted seeds.")
for row in rows:
    if int(row["L"]) != 500 or not math.isfinite(float(row["fpa"])):
        raise RuntimeError("Smoke test must use 500 auctions and preserve observed FPA revenue.")
    for composition in ("baseline", "add_type1", "add_type2"):
        for method in CDF_METHODS:
            value = row[f"{composition}__{method}"]
            if not value or not math.isfinite(float(value)):
                if not (row["fit_error"] or row[f"error__{method}"]):
                    raise RuntimeError("Every unavailable SPA estimate must have an explicit failure reason.")
PY

if [[ ! -f "$ANALYSIS_DIR/viewer_manifest.json" ]]; then
  echo "Smoke test failed: viewer manifest not generated at $ANALYSIS_DIR/viewer_manifest.json" >&2
  exit 1
fi

echo "Smoke test passed with test-only small settings"
