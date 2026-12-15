from pathlib import Path

import numpy as np

from heterogeneous_auctions.simulation.raw_batches import (
    RunManifestError,
    build_run_manifest,
    configuration_hash,
    raw_batch_relative_path,
    read_raw_batch,
    read_run_manifest,
    update_run_manifest_status,
    write_raw_batch,
    write_run_manifest,
)
import pytest


def test_raw_batch_round_trip_without_pickle(tmp_path: Path) -> None:
    config_hash = configuration_hash({"scenario": "test", "L": 100})
    outputs = [
        {
            "seed": seed,
            "x": np.array([0.0, 1.0]),
            "y": np.array([[seed, seed + 1.0], [seed + 2.0, seed + 3.0]]),
            "is_multi_type": True,
            "counterfactual_row": {"seed": seed, "rev_spa_hat_normalize": seed / 10.0},
        }
        for seed in (1, 2)
    ]
    path = tmp_path / raw_batch_relative_path("scenario=test/L=100/bandwidth=1", [1, 2])
    write_raw_batch(path, outputs, run_configuration_hash=config_hash)

    loaded = read_raw_batch(
        path,
        expected_configuration_hash=config_hash,
        expected_seeds=[1, 2],
    )

    assert [row["seed"] for row in loaded] == [1, 2]
    assert np.array_equal(loaded[1]["y"], outputs[1]["y"])
    assert loaded[0]["counterfactual_row"]["rev_spa_hat_normalize"] == 0.1


def test_run_manifest_round_trip_and_status_update(tmp_path: Path) -> None:
    manifest = build_run_manifest(
        run_id="test-run",
        code_commit="abc123",
        configuration={"scenarios": [{"id": "placebo"}], "n_sims": 10},
    )
    path = write_run_manifest(tmp_path, manifest)
    assert path.name == "run_manifest.json"
    assert read_run_manifest(tmp_path)["status"] == "configured"
    update_run_manifest_status(tmp_path, "complete")
    assert read_run_manifest(tmp_path)["status"] == "complete"


def test_run_manifest_rejects_reusing_directory_for_different_configuration(tmp_path: Path) -> None:
    first = build_run_manifest(run_id="test-run", code_commit="abc", configuration={"n_sims": 10})
    second = build_run_manifest(run_id="test-run", code_commit="def", configuration={"n_sims": 20})
    write_run_manifest(tmp_path, first)
    with pytest.raises(RunManifestError, match="different simulation configuration"):
        write_run_manifest(tmp_path, second)
