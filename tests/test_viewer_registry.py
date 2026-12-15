import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_viewer_registry.py"
SPEC = importlib.util.spec_from_file_location("build_viewer_registry", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
VIEWER_REGISTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VIEWER_REGISTRY)
discover_viewer_datasets = VIEWER_REGISTRY.discover_viewer_datasets
write_viewer_registry = VIEWER_REGISTRY.write_viewer_registry

MANIFEST_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_viewer_manifest.py"
MANIFEST_SPEC = importlib.util.spec_from_file_location("build_viewer_manifest", MANIFEST_SCRIPT_PATH)
assert MANIFEST_SPEC is not None and MANIFEST_SPEC.loader is not None
VIEWER_MANIFEST = importlib.util.module_from_spec(MANIFEST_SPEC)
MANIFEST_SPEC.loader.exec_module(VIEWER_MANIFEST)
write_viewer_manifest = VIEWER_MANIFEST.write_viewer_manifest
discover_analysis_roots = VIEWER_MANIFEST.discover_analysis_roots


def _write_summary(analysis_root: Path, contents: str) -> None:
    summary_path = analysis_root / "simulation_csvs" / "summary_metrics.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(contents, encoding="utf-8")


def test_registry_discovers_runs_and_deduplicates_current_outputs(tmp_path: Path) -> None:
    regular = tmp_path / "outputs" / "aws-runs" / "full-5000-grid1000-cf250-2026-08-11" / "final" / "analysis"
    placebo = tmp_path / "outputs" / "aws-runs" / "symmetric-placebo-2026-08-18-v1" / "final" / "analysis"
    local_run = tmp_path / "outputs" / "runs" / "local-20260824-120000" / "analysis"
    legacy_local = tmp_path / "outputs" / "analysis"
    _write_summary(regular, "scenario_id,L\nhetero_all,100\n")
    _write_summary(placebo, "scenario_id,L\nsymmetric_types_all,100\n")
    _write_summary(local_run, "scenario_id,L\nhomo_all,100\n")
    _write_summary(legacy_local, "scenario_id,L\nhetero_all,100\n")

    datasets = discover_viewer_datasets(tmp_path)

    assert [dataset["id"] for dataset in datasets] == [
        "full-5000-grid1000-cf250-2026-08-11",
        "symmetric-placebo-2026-08-18-v1",
        "local-20260824-120000",
    ]
    assert datasets[0]["label"].startswith("Historical regular")
    assert datasets[1]["label"].startswith("Historical symmetric placebo")
    assert datasets[2]["label"].startswith("Local run")
    assert datasets[0]["analysis_root"].startswith("../aws-runs/")
    assert datasets[2]["analysis_root"].startswith("../runs/")


def test_registry_writer_creates_viewer_payload(tmp_path: Path) -> None:
    _write_summary(
        tmp_path / "outputs" / "runs" / "local-20260824-120000" / "analysis",
        "scenario_id,L\nhomo_all,100\n",
    )

    output_path = write_viewer_registry(tmp_path)

    assert output_path == tmp_path / "outputs" / "viewer" / "viewer_datasets.json"
    assert '"local-20260824-120000"' in output_path.read_text(encoding="utf-8")


def _write_cdf_results(analysis_root: Path, mean: float = 1.43) -> None:
    study_root = analysis_root / "counterfactuals" / "cdf_study"
    study_root.mkdir(parents=True, exist_ok=True)
    (study_root / "counterfactual_summary.csv").write_text(
        f"sample,L,composition,method,mean\nall_valid,500,baseline,support_endpoints,{mean}\n",
        encoding="utf-8",
    )
    (study_root / "counterfactual_five_methods_paper.png").touch()


def test_cdf_only_run_is_registered_and_its_nested_paper_plot_is_discovered(tmp_path: Path) -> None:
    analysis_root = tmp_path / "outputs" / "runs" / "counterfactuals-10000-20261121" / "analysis"
    _write_cdf_results(analysis_root)

    datasets = discover_viewer_datasets(tmp_path)
    assert [dataset["id"] for dataset in datasets] == ["counterfactuals-10000-20261121"]
    assert discover_analysis_roots(tmp_path) == [analysis_root]
    payload = json.loads(write_viewer_manifest(analysis_root).read_text(encoding="utf-8"))
    assert payload["cdf_counterfactual_plots"] == ["counterfactual_five_methods_paper.png"]
    assert payload["density_plots"] == []


def test_registry_keeps_full_runs_with_different_cdf_results(tmp_path: Path) -> None:
    roots = [tmp_path / "outputs" / "runs" / name / "analysis" for name in ("density", "full-a", "full-b")]
    for root in roots:
        _write_summary(root, "scenario_id,L\nhetero_winner,500\n")
    _write_cdf_results(roots[1], mean=1.43)
    _write_cdf_results(roots[2], mean=1.44)
    assert len(discover_viewer_datasets(tmp_path)) == 3


def test_manifest_records_plot_axis_contract_version(tmp_path: Path) -> None:
    output_path = write_viewer_manifest(tmp_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["plot_axis_contract_version"] == "2026-08-v2"


def test_manifest_discovery_includes_local_and_aws_runs(tmp_path: Path) -> None:
    local = tmp_path / "outputs" / "runs" / "local-20260824-120000" / "analysis"
    aws = tmp_path / "outputs" / "aws-runs" / "regular" / "final" / "analysis"
    _write_summary(local, "scenario_id,L\nhomo_all,100\n")
    _write_summary(aws, "scenario_id,L\nhetero_all,100\n")

    assert discover_analysis_roots(tmp_path) == [local, aws]


def test_viewer_preserves_values_when_type_changes() -> None:
    viewer_source = (REPO_ROOT / "src" / "heterogeneous_auctions" / "viewer" / "index.html").read_text(
        encoding="utf-8"
    )

    type_handler = viewer_source.split('els.typeSelect.addEventListener("change"', maxsplit=1)[1].split(
        "els.sampleSlider.addEventListener", maxsplit=1
    )[0]
    assert "selectionSnapshot()" in type_handler
    assert "restoreControlValues(snapshot)" in type_handler
    assert "state.sampleIndex = 0" not in type_handler
    assert "state.bandwidthIndex = 0" not in type_handler
    assert "state.preferredBandwidthValue ?? bandwidthCurrent()" in viewer_source


def test_viewer_keeps_dataset_image_lookups_isolated() -> None:
    viewer_source = (REPO_ROOT / "src" / "heterogeneous_auctions" / "viewer" / "index.html").read_text(
        encoding="utf-8"
    )

    root_lookup = viewer_source.split("function uniqueRootsForLookup()", maxsplit=1)[1].split(
        "function buildUrlCandidates", maxsplit=1
    )[0]
    assert "state.datasets.length" in root_lookup
    assert "? [state.analysisRoot]" in root_lookup


def test_viewer_css_contains_sidebar_and_plot_overflow_guards() -> None:
    viewer_source = (REPO_ROOT / "src" / "heterogeneous_auctions" / "viewer" / "index.html").read_text(
        encoding="utf-8"
    )

    assert ".controls {\n        min-width: 0;" in viewer_source
    assert "select {\n        width: 100%;" in viewer_source
    assert ".viewer {\n        min-width: 0;\n        overflow: hidden;" in viewer_source
    assert "aspect-ratio: 5 / 3;" in viewer_source
    assert "@media (max-width: 1500px)" in viewer_source


def test_viewer_uses_canonical_plot_names_and_reads_legacy_downloads() -> None:
    viewer_source = (REPO_ROOT / "src" / "heterogeneous_auctions" / "viewer" / "index.html").read_text(
        encoding="utf-8"
    )

    assert "summary_metrics.csv" in viewer_source
    assert 'expectedPlotAxisContractVersion = "2026-08-v2"' in viewer_source
    assert "bandwidth_study_summary.csv" not in viewer_source
    assert "bandwidth_study_${slug}_${metricToBandwidthFileSlug" not in viewer_source
    assert "density_${slug}_L${L}_bw${bwTag}.png" in viewer_source
    assert "pointwise_${metric}_${slug}_L${L}_bw${bwTag}.png" in viewer_source
    assert "weighted_${metric}_by_bandwidth_${slug}.png" in viewer_source
    assert "legacyScalarTag" in viewer_source
    assert "function scalarTag" not in viewer_source
