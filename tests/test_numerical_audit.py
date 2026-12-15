import json
from types import SimpleNamespace

import pandas as pd
import pytest

from heterogeneous_auctions.simulation import numerical_audit as audit


def summary(path):
    rows = [{"sample": sample, "L": 500, "composition": composition, "method": method,
             "valid": 10000, "mcse": .01 if sample == "matched" else .5}
            for sample in ("matched", "all_valid")
            for composition in ("baseline", "add_type1", "add_type2")
            for method in audit.CDF_METHODS]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_grid_audit_pairs_identical_samples_and_uses_actual_matched_mcse(tmp_path, monkeypatch):
    source = tmp_path / "summary.csv"
    summary(source)
    samples, fits = [], []

    def sample(**kwargs):
        samples.append(kwargs)
        return {"unique_sample": len(samples)}

    def evaluate(data, dgp, compositions, density_grid_size, first_step_grid_size, exact):
        fits.append((data, first_step_grid_size, exact))
        value = first_step_grid_size / 1000000 + int(exact) * .001
        return {c: {m: value for m in audit.CDF_METHODS} for c in compositions}

    monkeypatch.setattr(audit, "_evaluate", evaluate)
    monkeypatch.setattr(audit, "implementation_provenance", lambda *args: {"test": "fixed"})
    monkeypatch.setattr(audit, "scientific_configuration", lambda *args: {})
    dgp = SimpleNamespace(n1=3, n2=2, sample=sample)
    report = audit.run_cdf_grid_audit(dgp, source, tmp_path / "audit", l_values=(500,),
                                    seeds=(7, 9), audit_dgp=False)
    assert samples == [{"L": 500, "seed": s, "winner_only": True} for s in (7, 9)]
    assert len(fits) == 7
    assert all(item[0] is fits[0][0] for item in fits[:4])
    assert all(item[0] is fits[4][0] for item in fits[4:])
    assert sum(exact for _, _, exact in fits) == 1
    comparisons = pd.read_csv(tmp_path / "audit" / "grid_comparisons.csv")
    assert len(comparisons) == 75
    assert comparisons.mc_replications.eq(10000).all()
    assert comparisons.mcse.eq(.01).all()
    assert report["max_absolute_difference_in_mcse"] == pytest.approx(3)
    assert report["complete"] is True
    assert json.loads((tmp_path / "audit" / "grid_audit.json").read_text()) == report


def test_grid_audit_rejects_incomplete_reference_before_sampling(tmp_path):
    source = tmp_path / "summary.csv"
    summary(source)
    dgp = SimpleNamespace(n1=3, n2=2)
    with pytest.raises(ValueError, match="positive MCSE"):
        audit.run_cdf_grid_audit(dgp, source, tmp_path, l_values=(2500,), seeds=(1,))


def test_grid_audit_never_labels_source_changes_complete(tmp_path, monkeypatch):
    source = tmp_path / "summary.csv"
    summary(source)
    versions = iter(({"source": "before"}, {"source": "after"}))
    monkeypatch.setattr(audit, "implementation_provenance", lambda *args: next(versions))
    monkeypatch.setattr(audit, "scientific_configuration", lambda *args: {})
    monkeypatch.setattr(audit, "_evaluate", lambda sample, dgp, cs, *args: {
        c: {m: 1.0 for m in audit.CDF_METHODS} for c in cs})
    dgp = SimpleNamespace(n1=3, n2=2, sample=lambda **kwargs: None)
    with pytest.raises(ValueError, match="Sources changed"):
        audit.run_cdf_grid_audit(dgp, source, tmp_path / "audit", l_values=(500,),
                                 seeds=(1,), audit_dgp=False)
    assert json.loads((tmp_path / "audit" / "grid_audit.json").read_text())["complete"] is False
    assert not (tmp_path / "audit" / "grid_comparisons.csv").exists()
