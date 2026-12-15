#!/usr/bin/env python3
"""Build a lightweight manifest of available viewer plot files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from heterogeneous_auctions.plot_contract import PLOT_AXIS_CONTRACT_VERSION


def _list_png_names(folder: Path) -> list[str]:
    if not folder.exists():
        return []
    return sorted(p.name for p in folder.glob("*.png"))


def write_viewer_manifest(analysis_root: Path) -> Path:
    payload = {
        "plot_axis_contract_version": PLOT_AXIS_CONTRACT_VERSION,
        "density_plots": _list_png_names(analysis_root / "density_plots"),
        "mse_pseudoval_plots": _list_png_names(analysis_root / "MSE_pseudoval_plots"),
        "mse_bandwidth_plots": _list_png_names(analysis_root / "MSE_bandwidth_plots"),
        "counterfactual_plots": _list_png_names(analysis_root / "counterfactuals"),
        "cdf_counterfactual_plots": _list_png_names(analysis_root / "counterfactuals" / "cdf_study"),
    }

    output_path = analysis_root / "viewer_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def discover_analysis_roots(repo_root: Path) -> list[Path]:
    outputs_root = repo_root / "outputs"
    candidates = [
        *(path / "analysis" for path in sorted((outputs_root / "runs").glob("*")) if path.is_dir()),
        *(
            path / "final" / "analysis"
            for path in sorted((outputs_root / "aws-runs").glob("*"))
            if path.is_dir()
        ),
        outputs_root / "analysis",
    ]
    return [
        path
        for path in candidates
        if (path / "simulation_csvs" / "summary_metrics.csv").is_file()
        or (path / "counterfactuals" / "cdf_study" / "counterfactual_summary.csv").is_file()
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    analysis_roots = (
        [Path(sys.argv[1]).expanduser().resolve()]
        if len(sys.argv) > 1
        else discover_analysis_roots(repo_root)
    )
    for analysis_root in analysis_roots:
        print(f"Wrote {write_viewer_manifest(analysis_root)}")


if __name__ == "__main__":
    main()
