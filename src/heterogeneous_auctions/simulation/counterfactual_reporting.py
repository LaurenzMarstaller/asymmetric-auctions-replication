from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_counterfactual_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize simulation-level metrics with empirical 5th/95th percentiles."""
    if runs.empty:
        raise ValueError("runs table is empty.")

    records: list[dict] = []
    for column in runs.columns:
        if column in {"rep", "sim_id", "seed"}:
            continue
        series = pd.to_numeric(runs[column], errors="coerce").to_numpy(dtype=float)
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            continue
        if column.endswith("_true"):
            records.append(
                {
                    "metric": column,
                    "kind": "true",
                    "value": float(np.mean(finite)),
                    "mean": np.nan,
                    "variance": np.nan,
                    "p5": np.nan,
                    "p95": np.nan,
                    "n_sims": int(finite.size),
                }
            )
            continue
        mean = float(np.mean(finite))
        variance = float(np.var(finite, ddof=1)) if finite.size > 1 else 0.0
        p5, p95 = np.percentile(finite, [5, 95])
        records.append(
            {
                "metric": column,
                "kind": "estimated",
                "value": np.nan,
                "mean": mean,
                "variance": variance,
                "p5": float(p5),
                "p95": float(p95),
                "n_sims": int(finite.size),
            }
        )
    if not records:
        raise ValueError("No numeric metrics found in runs table.")
    return pd.DataFrame(records).sort_values(["kind", "metric"]).reset_index(drop=True)
