from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .scenario_metrics import (
    COUNTERFACTUAL_ESTIMATE_COLUMNS,
    COUNTERFACTUAL_REVENUE_COLUMNS,
    COUNTERFACTUAL_SOLVER_COLUMNS,
    DENSITY_COLUMNS,
    POINTWISE_COLUMNS,
    SCENARIO_COLUMNS,
    SUMMARY_COLUMNS,
    counterfactual_estimate_table,
    scenario_density_frames,
    scenario_metric_records,
    scenario_pointwise_frames,
)
from .simulation_runner import run_simulation


ExecutionStage = Literal["all", "compute", "analyze"]


@dataclass
class ScenarioRunResult:
    summary_csv: Path | None
    pointwise_csv: Path | None
    density_csv: Path | None
    counterfactual_summary_csv: Path | None
    counterfactual_estimates_csv: Path | None
    counterfactual_solver_csv: Path | None


@dataclass
class ScenarioTables:
    summary: pd.DataFrame
    pointwise: pd.DataFrame
    density: pd.DataFrame
    revenue_summary: pd.DataFrame
    solver_diagnostics: pd.DataFrame
    counterfactual_estimates: pd.DataFrame


def _empty_tables() -> ScenarioTables:
    return ScenarioTables(
        summary=pd.DataFrame(columns=SUMMARY_COLUMNS),
        pointwise=pd.DataFrame(columns=POINTWISE_COLUMNS),
        density=pd.DataFrame(columns=DENSITY_COLUMNS),
        revenue_summary=pd.DataFrame(columns=COUNTERFACTUAL_REVENUE_COLUMNS),
        solver_diagnostics=pd.DataFrame(columns=COUNTERFACTUAL_SOLVER_COLUMNS),
        counterfactual_estimates=pd.DataFrame(columns=COUNTERFACTUAL_ESTIMATE_COLUMNS),
    )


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


def scenario_runner(
    scenario_id: str,
    spec: dict,
    L: int,
    bandwidth_scalar: float,
    n_sims: int,
    seed_start: int = 1,
    n_jobs: int = 1,
    progress_every: int = 10,
    raw_batch_dir: Path | str | None = None,
    raw_batch_size: int = 50,
    stage: ExecutionStage = "all",
    run_counterfactual: bool | None = None,
    counterfactual_config: dict | None = None,
    counterfactual_theory_grid_size: int = 1500,
) -> ScenarioTables:
    """Compute or analyze one `(scenario, L, bandwidth)` setting.

    A counterfactual-enabled scenario produces ordinary density/MSE tables and
    counterfactual tables from the same fitted seed records.
    """
    if stage not in {"all", "compute", "analyze"}:
        raise ValueError(f"Unsupported execution stage: {stage!r}")
    scenario_meta = _scenario_meta_from_spec(scenario_id, spec)
    scenario_meta.update(
        {
            "n_sims": int(n_sims),
            "seed_start": int(seed_start),
            "seed_end": int(seed_start) + int(n_sims) - 1,
        }
    )
    seeds = list(range(int(seed_start), int(seed_start) + int(n_sims)))
    counterfactual = (
        bool(spec.get("counterfactual", False))
        if run_counterfactual is None
        else bool(run_counterfactual)
    )
    config = dict(counterfactual_config or spec.get("counterfactual_config") or {})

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
        counterfactual=counterfactual,
        counterfactual_config=config,
        counterfactual_theory_grid_size=int(counterfactual_theory_grid_size),
        raw_batch_dir=raw_batch_dir,
        raw_batch_prefix=f"scenario={source_id}/L={int(L)}/bandwidth={float(bandwidth_scalar):g}",
        raw_batch_size=int(raw_batch_size),
        raw_batch_context={"scenario_id": source_id, "scenario": dict(source["meta"])},
        paired_view=spec.get("paired_view"),
        compute_missing=stage != "analyze",
        aggregate=stage != "compute",
    )
    if stage == "compute":
        print(f"Saved raw batches for scenario={scenario_id}, L={int(L)}, bandwidth={float(bandwidth_scalar):g}")
        return _empty_tables()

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

    revenue_summary = pd.DataFrame(columns=COUNTERFACTUAL_REVENUE_COLUMNS)
    solver_diagnostics = pd.DataFrame(columns=COUNTERFACTUAL_SOLVER_COLUMNS)
    estimates = pd.DataFrame(columns=COUNTERFACTUAL_ESTIMATE_COLUMNS)
    if counterfactual:
        context = {key: scenario_meta[key] for key in SCENARIO_COLUMNS if key in scenario_meta}
        context.update(
            {
                "L": int(L),
                "bandwidth_scalar": float(bandwidth_scalar),
                "n_sims": int(n_sims),
                "seed_start": int(seed_start),
                "seed_end": int(seed_start) + int(n_sims) - 1,
            }
        )
        revenue_summary = sim_out["counterfactual_revenue_summary"].assign(**context)
        revenue_summary["theoretical_revenue_error"] = str(sim_out.get("theoretical_revenue_error", ""))
        revenue_summary = revenue_summary.reindex(columns=COUNTERFACTUAL_REVENUE_COLUMNS)
        solver_diagnostics = sim_out["counterfactual_solver_diagnostics"].assign(**context)
        solver_diagnostics = solver_diagnostics.reindex(columns=COUNTERFACTUAL_SOLVER_COLUMNS)
        estimates = counterfactual_estimate_table(sim_out["counterfactual_runs_df"], context)

    print(f"Analyzed scenario={scenario_id}, L={int(L)}, bandwidth={float(bandwidth_scalar):g}")
    return ScenarioTables(
        summary=summary,
        pointwise=pointwise,
        density=density,
        revenue_summary=revenue_summary,
        solver_diagnostics=solver_diagnostics,
        counterfactual_estimates=estimates,
    )


def scenario_orchestrator(
    scenario_specs: dict,
    l_values: list[int],
    bandwidth_factors: list[float],
    n_sims: int,
    seed_start: int = 1,
    n_jobs: int = 1,
    progress_every: int = 10,
    analysis_root: Path | str = Path("outputs/analysis"),
    scenario_l_values: dict[str, list[int]] | None = None,
    scenario_bandwidth_factors: dict[str, list[float]] | None = None,
    raw_batch_dir: Path | str | None = None,
    raw_batch_size: int = 50,
    stage: ExecutionStage = "all",
    counterfactual_bandwidths: list[float] | None = None,
    counterfactual_config: dict | None = None,
    counterfactual_theory_grid_size: int = 1500,
    scenario_settings: dict[str, list[tuple[int, float]]] | None = None,
) -> ScenarioRunResult:
    """Run declared settings and optionally build all analysis CSVs.

    ``scenario_settings`` supplies explicit (auction count, bandwidth) pairs,
    avoiding an unnecessary Cartesian product. The older rectangular arguments
    remain available for other experiments. Validate the whole plan before work.
    """
    if stage not in {"all", "compute", "analyze"}:
        raise ValueError(f"Unsupported execution stage: {stage!r}")
    if raw_batch_dir is None:
        raise ValueError("raw_batch_dir is required so every fitted seed is reproducibly retained.")

    if scenario_settings is not None:
        if set(scenario_settings) != set(scenario_specs):
            raise ValueError("scenario_settings must specify exactly the selected scenarios.")
        if scenario_l_values is not None or scenario_bandwidth_factors is not None:
            raise ValueError("Use explicit scenario_settings or rectangular scenario overrides, not both.")
        planned = scenario_settings
    else:
        planned = {
            name: [(size, bandwidth)
                   for size in (scenario_l_values or {}).get(name, l_values)
                   for bandwidth in (scenario_bandwidth_factors or {}).get(name, bandwidth_factors)]
            for name in scenario_specs
        }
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

    collected: dict[str, list[pd.DataFrame]] = {
        "summary": [],
        "pointwise": [],
        "density": [],
        "revenue": [],
        "estimates": [],
        "solver": [],
    }
    cf_bandwidths = [1.0] if counterfactual_bandwidths is None else [
        float(value) for value in counterfactual_bandwidths
    ]
    for scenario_id, spec in scenario_specs.items():
        for l_value, bandwidth in validated[scenario_id]:
            run_counterfactual = bool(spec.get("counterfactual", False)) and any(
                np.isclose(bandwidth, value) for value in cf_bandwidths
            )
            tables = scenario_runner(
                scenario_id=scenario_id,
                spec=spec,
                L=l_value,
                bandwidth_scalar=bandwidth,
                n_sims=int(n_sims),
                seed_start=int(seed_start),
                n_jobs=int(n_jobs),
                progress_every=int(progress_every),
                raw_batch_dir=raw_batch_dir,
                raw_batch_size=int(raw_batch_size),
                stage=stage,
                run_counterfactual=run_counterfactual,
                counterfactual_config=counterfactual_config,
                counterfactual_theory_grid_size=int(counterfactual_theory_grid_size),
            )
            collected["summary"].append(tables.summary)
            collected["pointwise"].append(tables.pointwise)
            collected["density"].append(tables.density)
            collected["revenue"].append(tables.revenue_summary)
            collected["estimates"].append(tables.counterfactual_estimates)
            collected["solver"].append(tables.solver_diagnostics)

    if stage == "compute":
        return ScenarioRunResult(None, None, None, None, None, None)

    root = Path(analysis_root)
    baseline_dir = root / "simulation_csvs"
    counterfactual_dir = root / "counterfactuals"
    return ScenarioRunResult(
        summary_csv=_write_table(_combine(collected["summary"], SUMMARY_COLUMNS), baseline_dir / "summary_metrics.csv", SUMMARY_COLUMNS),
        pointwise_csv=_write_table(_combine(collected["pointwise"], POINTWISE_COLUMNS), baseline_dir / "pointwise_metrics.csv", POINTWISE_COLUMNS),
        density_csv=_write_table(_combine(collected["density"], DENSITY_COLUMNS), baseline_dir / "density_metrics.csv", DENSITY_COLUMNS),
        counterfactual_summary_csv=_write_table(_combine(collected["revenue"], COUNTERFACTUAL_REVENUE_COLUMNS), counterfactual_dir / "counterfactual_summary.csv", COUNTERFACTUAL_REVENUE_COLUMNS),
        counterfactual_estimates_csv=_write_table(_combine(collected["estimates"], COUNTERFACTUAL_ESTIMATE_COLUMNS), counterfactual_dir / "counterfactual_estimates.csv", COUNTERFACTUAL_ESTIMATE_COLUMNS),
        counterfactual_solver_csv=_write_table(_combine(collected["solver"], COUNTERFACTUAL_SOLVER_COLUMNS), counterfactual_dir / "counterfactual_solver_diagnostics.csv", COUNTERFACTUAL_SOLVER_COLUMNS),
    )
