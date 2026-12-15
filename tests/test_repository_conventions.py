from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_agents_file_exists() -> None:
    assert (REPO_ROOT / "AGENTS.md").exists()


def test_legacy_source_snapshot_removed() -> None:
    assert not (REPO_ROOT / "simulation" / "source_snapshot").exists()


def test_deprecated_cli_package_removed() -> None:
    assert not (REPO_ROOT / "src" / "heterogeneous_auctions" / "cli").exists()
