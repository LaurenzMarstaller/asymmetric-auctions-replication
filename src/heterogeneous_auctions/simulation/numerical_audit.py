"""Paired numerical sensitivity checks for the notebook's five-method study.

This is a diagnostic on specified samples, not a uniform numerical error bound.
It does not overwrite production fits or choose grids from simulated outcomes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import roots_legendre

from .cdf_counterfactuals import CDF_METHODS, compute_five_cdf_counterfactuals
from .dgp import Heterogeneous_GPV_DGP
from .estimators import GPV_Estimator_Two_Types_Winner_Only
from .provenance import implementation_provenance, scientific_configuration


AUDIT_SEEDS = (310001, 310017, 310101, 310251, 310499, 1, 5000, 10000)


def _fpa_reference(dgp, order):
    x, weights = roots_legendre(order)
    z, weights = (x + 1) / 2, weights / 2
    b1 = np.asarray(dgp.bidOne(dgp.dgp1.F_inv(z ** (1 / dgp.n1))))
    b2 = np.asarray(dgp.bidTwo(dgp.dgp2.F_inv(z ** (1 / dgp.n2))))
    return float(weights @ np.maximum(b1[:, None], b2[None, :]) @ weights)


def audit_dgp_grid(dgp):
    """Refine the generating equilibrium and its FPA-reference quadrature."""
    if not dgp._bid_out.get("converged", False):
        raise ValueError("The baseline generating equilibrium did not converge.")
    settings = dict(dgp.actual_solver_settings)
    report = {"baseline_requested_solver_settings": dict(dgp.solver_settings),
              "baseline_solver_settings": settings,
              "baseline_quadrature": {str(n): _fpa_reference(dgp, n) for n in (250, 500, 1000, 2000)},
              "dgp_grid_refinement": []}
    values = np.linspace(dgp.a, dgp.b, 10001)
    for factor in (2, 4):
        refined_settings = {**settings, "n_grid": factor * settings["n_grid"]}
        refined = Heterogeneous_GPV_DGP(
            a=dgp.a, b=dgp.b, n1=dgp.n1, n2=dgp.n2,
            mu1=dgp.mu1, sigma1=dgp.sigma1, mu2=dgp.mu2, sigma2=dgp.sigma2,
            value_distribution1=dgp.dgp1.value_distribution,
            value_distribution2=dgp.dgp2.value_distribution,
            symmetric_equilibrium=dgp.symmetric_equilibrium, **refined_settings,
        )
        if not refined._bid_out.get("converged", False):
            raise ValueError(f"Refined DGP equilibrium did not converge: {refined_settings}")
        report["dgp_grid_refinement"].append({
            "requested_grid": refined_settings["n_grid"],
            "actual_solver_settings": refined.actual_solver_settings,
            "fpa_quad_1000": _fpa_reference(refined, 1000),
            "fpa_quad_2000": _fpa_reference(refined, 2000),
            "max_abs_bid_difference_type1": float(np.max(np.abs(refined.bidOne(values) - dgp.bidOne(values)))),
            "max_abs_bid_difference_type2": float(np.max(np.abs(refined.bidTwo(values) - dgp.bidTwo(values)))),
            "converged": True,
        })
    return report


def _evaluate(sample, dgp, compositions, density_grid_size, first_step_grid_size, exact):
    fit = GPV_Estimator_Two_Types_Winner_Only(kernel="triweight")
    try:
        fit.fit(sample, I=dgp.I, n1=dgp.n1, n2=dgp.n2, bandwidth_scalar=1.0,
                grid_size=density_grid_size, v_grid_min=0.0, v_grid_max=2.6,
                bid_interior_bounds=None, robust_bandwidth=False,
                first_step_grid_size=first_step_grid_size, exact_smoothing=exact)
    except ValueError as exc:
        if "density is unavailable: positive finite" not in str(exc) or not fit.primitive_cdf_by_type:
            raise
    result = compute_five_cdf_counterfactuals(
        fit.primitive_cdf_by_type[1], fit.primitive_cdf_by_type[2],
        support=(dgp.a, dgp.b), compositions=compositions,
    )
    if result["errors"]:
        raise ValueError(f"Numerical-audit fit failed: {result['errors']}")
    return result["revenues"]


def run_cdf_grid_audit(dgp, summary_path, output_dir, *, l_values=(500, 2500, 25000),
                       seeds=AUDIT_SEEDS, density_grid_size=1000, audit_dgp=True):
    """Compare fixed samples on 1x/2x/4x FFT grids and exact kernel sums.

    The first seed at each L also uses exact smoothing. Differences are scaled
    by the *actual*, matched-seed Monte Carlo SE in the supplied summary. A new
    audit always recomputes its diagnostic samples; production CSVs are read-only.
    """
    for name, values, minimum in (("l_values", l_values, 10), ("seeds", seeds, 0)):
        if (not values or len(set(values)) != len(values)
                or any(isinstance(v, bool) or not np.isfinite(v) or int(v) != v or v < minimum for v in values)):
            raise ValueError(f"{name} must contain distinct integers >= {minimum}.")
    if isinstance(density_grid_size, bool) or int(density_grid_size) != density_grid_size or density_grid_size < 100:
        raise ValueError("density_grid_size must be an integer >= 100.")
    summary_path, output_dir = Path(summary_path), Path(output_dir)
    summary = pd.read_csv(summary_path)
    summary = summary[(summary["sample"] == "matched") & (summary.method != "fpa")]
    compositions = {"baseline": (dgp.n1, dgp.n2), "add_type1": (dgp.n1 + 1, dgp.n2),
                    "add_type2": (dgp.n1, dgp.n2 + 1)}
    references = {}
    for size in l_values:
        for composition in compositions:
            for method in CDF_METHODS:
                rows = summary[(summary.L == size) & (summary.composition == composition) & (summary.method == method)]
                if len(rows) != 1 or rows.valid.iloc[0] < 2 or not np.isfinite(rows.mcse.iloc[0]) or rows.mcse.iloc[0] <= 0:
                    raise ValueError(f"Need one matched summary with positive MCSE: {(size, composition, method)}")
                references[size, composition, method] = rows.iloc[0]
    provenance = implementation_provenance(dgp)
    report = {"purpose": "Paired FFT/exact-kernel differences relative to actual matched-sample MCSE",
              "producing_provenance": provenance, "dgp": scientific_configuration(dgp),
              "summary_source": str(summary_path.resolve()),
              "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
              "L_values": list(l_values), "seeds": list(seeds), "density_grid_size": density_grid_size,
              "exact_kernel_seeds": [seeds[0]], "complete": False,
              "limitation": "Representative fixed samples; not a uniform numerical error bound."}
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "grid_audit.json"
    comparisons_path = output_dir / "grid_comparisons.csv"

    def write_report():
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(report_path)

    write_report()
    comparisons = []
    for size in l_values:
        for seed in seeds:
            sample = dgp.sample(L=size, seed=seed, winner_only=True)
            base_grid = max(10000, size)
            baseline = _evaluate(sample, dgp, compositions, density_grid_size, base_grid, False)
            variants = [("fft_2x", 2 * base_grid, False), ("fft_4x", 4 * base_grid, False)]
            if seed == seeds[0]:
                variants.append(("exact", base_grid, True))
            for name, grid, exact in variants:
                current = _evaluate(sample, dgp, compositions, density_grid_size, grid, exact)
                for composition in compositions:
                    for method in CDF_METHODS:
                        reference = references[size, composition, method]
                        difference = current[composition][method] - baseline[composition][method]
                        comparisons.append({"L": size, "seed": seed, "variant": name,
                            "composition": composition, "method": method,
                            "difference": difference, "absolute_difference": abs(difference),
                            "mcse": float(reference.mcse), "mc_replications": int(reference.valid),
                            "difference_in_mcse": difference / reference.mcse})
            print(f"Grid audit: L={size}, seed={seed}", flush=True)
    if audit_dgp:
        report["dgp_grid_audit"] = audit_dgp_grid(dgp)
    if implementation_provenance(dgp) != provenance:
        raise ValueError("Sources changed during numerical audit; refusing mixed-provenance output.")
    frame = pd.DataFrame(comparisons)
    if not np.isfinite(frame[["difference", "difference_in_mcse"]].to_numpy()).all():
        raise ValueError("Nonfinite numerical audit comparison.")
    temporary = comparisons_path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(comparisons_path)
    report.update(complete=True, comparisons=len(frame),
                  max_absolute_difference=float(frame.absolute_difference.max()),
                  max_absolute_difference_in_mcse=float(frame.difference_in_mcse.abs().max()),
                  comparisons_sha256=hashlib.sha256(comparisons_path.read_bytes()).hexdigest())
    report["mean_shift_by_outcome"] = frame.groupby(["L", "variant", "composition", "method"]).agg(
        mean_signed_shift=("difference", "mean"), mean_shift_in_mcse=("difference_in_mcse", "mean"),
    ).reset_index().to_dict(orient="records")
    write_report()
    return report
