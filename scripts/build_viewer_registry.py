#!/usr/bin/env python3
"""Build the unified viewer's registry of locally available result sets."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _summary_paths(analysis_root: Path) -> list[Path]:
    """Include both studies so differing CDF results are never deduplicated away."""
    return [path for path in (
        analysis_root / "simulation_csvs" / "summary_metrics.csv",
        analysis_root / "counterfactuals" / "cdf_study" / "counterfactual_summary.csv",
    ) if path.is_file()]


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_label(run_id: str) -> str:
    normalized = run_id.lower()
    if "symmetric-placebo" in normalized:
        prefix = "Historical symmetric placebo"
    elif "full-5000" in normalized:
        prefix = "Historical regular"
    else:
        prefix = "Historical run"
    return f"{prefix} · {run_id}"


def discover_viewer_datasets(repo_root: Path) -> list[dict[str, str]]:
    outputs_root = repo_root / "outputs"
    viewer_root = outputs_root / "viewer"
    candidates: list[tuple[str, str, Path]] = []

    # Read existing local downloads; no cloud account or service is required.
    historical_runs_root = outputs_root / "aws-runs"
    if historical_runs_root.exists():
        for run_root in sorted(path for path in historical_runs_root.iterdir() if path.is_dir()):
            analysis_root = run_root / "final" / "analysis"
            if _summary_paths(analysis_root):
                candidates.append((run_root.name, _run_label(run_root.name), analysis_root))

    local_runs_root = outputs_root / "runs"
    if local_runs_root.exists():
        for run_root in sorted(path for path in local_runs_root.iterdir() if path.is_dir()):
            analysis_root = run_root / "analysis"
            if _summary_paths(analysis_root):
                candidates.append((run_root.name, f"Local run · {run_root.name}", analysis_root))

    # Keep results made before per-run output directories were introduced.
    local_analysis = outputs_root / "analysis"
    if _summary_paths(local_analysis):
        candidates.append(("legacy-local", "Legacy local outputs", local_analysis))

    datasets: list[dict[str, str]] = []
    seen_digests: set[tuple[tuple[str, str], ...]] = set()
    for dataset_id, label, analysis_root in candidates:
        digest = tuple((path.relative_to(analysis_root).as_posix(), _file_digest(path))
                       for path in _summary_paths(analysis_root))
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        relative_root = os.path.relpath(analysis_root, viewer_root).replace(os.sep, "/")
        datasets.append(
            {
                "id": dataset_id,
                "label": label,
                "analysis_root": relative_root,
            }
        )
    return datasets


def write_viewer_registry(repo_root: Path) -> Path:
    output_path = repo_root / "outputs" / "viewer" / "viewer_datasets.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"datasets": discover_viewer_datasets(repo_root)}
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    output_path = write_viewer_registry(repo_root)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
