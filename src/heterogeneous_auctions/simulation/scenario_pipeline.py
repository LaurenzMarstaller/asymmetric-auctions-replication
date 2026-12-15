"""Run the density settings declared in the replication notebook."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from .scenario_metrics import (DENSITY_COLUMNS, POINTWISE_COLUMNS, SUMMARY_COLUMNS,
                               scenario_density_frames, scenario_metric_records, scenario_pointwise_frames)
from .simulation_runner import run_simulation


@dataclass
class ScenarioRunResult:
    summary_csv: Path
    pointwise_csv: Path
    density_csv: Path


@dataclass
class ScenarioTables:
    summary: pd.DataFrame
    pointwise: pd.DataFrame
    density: pd.DataFrame


def _scenario_meta_from_spec(scenario_id: str, spec: dict) -> dict:
    meta = spec.get("meta")
    if not isinstance(meta, dict):
        raise ValueError(
            f"Scenario spec '{scenario_id}' must include a 'meta' dict with "
            "is_heterogeneous, winner_only, n1, n2, and total_bidders."
        )
    required = ("is_heterogeneous", "winner_only", "n1", "n2", "total_bidders")
    missing = [key for key in required if key not in meta]
    if missing:
        raise ValueError(f"Scenario spec '{scenario_id}' is missing meta keys: {', '.join(missing)}")
    out = dict(meta)
    out.setdefault("setting", scenario_id)
    out.setdefault("cdf_family_type1", np.nan)
    out.setdefault("cdf_family_type2", np.nan)
    out["scenario_id"] = scenario_id
    out["is_heterogeneous"] = bool(out["is_heterogeneous"])
    out["winner_only"] = bool(out["winner_only"])
    out["n1"] = int(out["n1"])
    out["n2"] = int(out["n2"])
    out["total_bidders"] = int(out["total_bidders"])
    return out


def _write_table(table: pd.DataFrame, path: Path, columns: list[str]) -> Path | None:
    if table.empty:
        return None
    unexpected = sorted(set(table.columns).difference(columns))
    if unexpected:
        raise ValueError(f"Unexpected columns for {path.name}: {', '.join(unexpected)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.reindex(columns=columns).to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def _combine(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    nonempty = [frame for frame in frames if not frame.empty]
    if not nonempty:
        return pd.DataFrame(columns=columns)
    return pd.concat(nonempty, ignore_index=True).reindex(columns=columns)


def scenario_runner(scenario_id, spec, L, bandwidth_scalar, n_sims, seed_start,
                    n_jobs, progress_every, raw_batch_dir, raw_batch_size):
    """Estimate and summarize one density setting, retaining fitted-seed checkpoints."""
    scenario_meta = _scenario_meta_from_spec(scenario_id, spec)
    scenario_meta.update(
        {
            "n_sims": int(n_sims),
            "seed_start": int(seed_start),
            "seed_end": int(seed_start) + int(n_sims) - 1,
        }
    )
    seeds = list(range(int(seed_start), int(seed_start) + int(n_sims)))
    # Matched arms share one DGP, one joint checkpoint and two reporting views.
    source = spec.get("matched_source", spec)
    source_id = source["meta"]["setting"] if "matched_source" in spec else scenario_id
    sim_out = run_simulation(
        source["dgp"],
        source["make_estimator"],
        L=int(L),
        I=scenario_meta["total_bidders"],
        n_sims=int(n_sims),
        seeds=seeds,
        sample_kwargs=source.get("sample_kwargs"),
        fit_kwargs=source.get("fit_kwargs"),
        true_density=spec.get("true_density"),
        n_jobs=int(n_jobs),
        progress_every=int(progress_every),
        bandwidth_scalar=float(bandwidth_scalar),
        counterfactual=False,
        raw_batch_dir=raw_batch_dir,
        raw_batch_prefix=f"scenario={source_id}/L={int(L)}/bandwidth={float(bandwidth_scalar):g}",
        raw_batch_size=int(raw_batch_size),
        raw_batch_context={"scenario_id": source_id, "scenario": dict(source["meta"])},
        paired_view=spec.get("paired_view"),
        compute_missing=True,
        aggregate=True,
    )
    summary = pd.DataFrame(
        scenario_metric_records(
            sim_out=sim_out,
            scenario_id=scenario_id,
            l_value=int(L),
            bandwidth_scalar=float(bandwidth_scalar),
            scenario_meta=scenario_meta,
        )
    ).reindex(columns=SUMMARY_COLUMNS)
    pointwise_frames = scenario_pointwise_frames(
        sim_out=sim_out,
        scenario_id=scenario_id,
        l_value=int(L),
        bandwidth_scalar=float(bandwidth_scalar),
    )
    density_frames = scenario_density_frames(
        sim_out=sim_out,
        scenario_id=scenario_id,
        l_value=int(L),
        bandwidth_scalar=float(bandwidth_scalar),
    )
    pointwise = _combine(pointwise_frames, POINTWISE_COLUMNS)
    density = _combine(density_frames, DENSITY_COLUMNS)

    return ScenarioTables(summary, pointwise, density)


def scenario_orchestrator(*, scenario_specs, scenario_settings, n_sims, seed_start,
                          n_jobs, progress_every, analysis_root, raw_batch_dir, raw_batch_size=50):
    """Run the paper's explicit (auction count, bandwidth) pairs for each scenario."""
    if set(scenario_settings) != set(scenario_specs):
        raise ValueError("scenario_settings must specify exactly the selected scenarios.")
    planned = scenario_settings
    validated = {}
    for name, pairs in planned.items():
        checked = []
        try:
            for size, bandwidth in pairs:
                if (isinstance(size, (bool, np.bool_)) or not np.isfinite(size)
                        or int(size) != size or size < 1
                        or isinstance(bandwidth, (bool, np.bool_))
                        or not np.isfinite(bandwidth) or bandwidth <= 0):
                    raise ValueError
                checked.append((int(size), float(bandwidth)))
            if not checked or len(set(checked)) != len(checked):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} requires distinct (positive integer L, positive finite bandwidth) pairs.") from exc
        validated[name] = checked

    collected = {"summary": [], "pointwise": [], "density": []}
    for scenario_id, spec in scenario_specs.items():
        for size, bandwidth in validated[scenario_id]:
            tables = scenario_runner(scenario_id, spec, size, bandwidth, int(n_sims), int(seed_start),
                                     int(n_jobs), int(progress_every), raw_batch_dir, int(raw_batch_size))
            for name in collected:
                collected[name].append(getattr(tables, name))
    folder = Path(analysis_root) / "simulation_csvs"
    return ScenarioRunResult(
        _write_table(_combine(collected["summary"], SUMMARY_COLUMNS), folder/"summary_metrics.csv", SUMMARY_COLUMNS),
        _write_table(_combine(collected["pointwise"], POINTWISE_COLUMNS), folder/"pointwise_metrics.csv", POINTWISE_COLUMNS),
        _write_table(_combine(collected["density"], DENSITY_COLUMNS), folder/"density_metrics.csv", DENSITY_COLUMNS),
    )
