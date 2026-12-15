"""Execute viewer selection/loading against a small DOM and fetch test double."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


VIEWER_PATH = Path(__file__).resolve().parents[1] / "src/heterogeneous_auctions/viewer/index.html"


def test_viewer_loads_cdf_only_and_full_runs_and_switches_back_to_density() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the optional executable viewer check")
    source = VIEWER_PATH.read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
    # Keep application functions unchanged; replace startup with a test-only handle.
    source = source.replace(
        "        init();",
        "globalThis.viewer = {state, els, bindEvents, loadSelectedDataset, buildPlotRequests, "
        "buildFileIndexFromManifest, selectionSnapshot};",
    )
    harness = r'''
const assert = require("node:assert/strict");
const vm = require("node:vm");
const elements = new Map();
const imageUrls = [];
class Element {
  constructor(tag = "div") {
    this.tag = tag; this.children = []; this.listeners = {}; this.value = "";
    this.hidden = false; this.disabled = false; this.classList = {add() {}, remove() {}};
  }
  set innerHTML(value) { this.children = []; }
  get options() { return this.children; }
  appendChild(child) { this.children.push(child); }
  addEventListener(event, handler) { this.listeners[event] = handler; }
  querySelectorAll() { return []; }
  set src(value) { imageUrls.push(value); queueMicrotask(() => this.onload()); }
}
global.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement(tag) { return new Element(tag); },
  addEventListener() {},
};
global.window = {location: {protocol: "http:"}};
for (const value of ["density", "mse_pseudo", "mse_bandwidth", "pseudo_bw", "counterfactual"]) {
  const option = new Element("option"); option.value = value;
  document.getElementById("view-select").appendChild(option);
}
const paper = "counterfactual_five_methods_paper.png";
const oldFigure = "counterfactual_five_methods.png";
const manifest = {plot_axis_contract_version: "2026-08-v2", cdf_counterfactual_plots: [oldFigure, paper]};
const fixtures = {
  "cdf/viewer_manifest.json": manifest,
  "cdf/counterfactuals/cdf_study/counterfactual_summary.csv": "sample,L,composition,method,mean\nall_valid,500,baseline,support_endpoints,1.43\n",
  "full/viewer_manifest.json": {...manifest, density_plots: ["density_hetero_winner_type_1_L500_bw1.png"]},
  "full/simulation_csvs/summary_metrics.csv": "scenario_id,type_label,L,bandwidth_scalar\nhetero_winner,type_1,500,1\n",
};
global.fetch = async (url) => ({
  ok: Object.hasOwn(fixtures, url),
  json: async () => fixtures[url],
  text: async () => fixtures[url],
});
vm.runInThisContext(SOURCE);
(async () => {
  const {state, els} = viewer;
  state.datasets = [{label: "CDF only", analysis_root: "cdf"}, {label: "Full", analysis_root: "full"}];
  viewer.bindEvents();
  await viewer.loadSelectedDataset();
  assert.deepEqual(state.scenarioIds, ["cdf_counterfactuals"]);
  assert.equal(state.viewMode, "counterfactual");
  assert.equal(els.viewSelect.value, "counterfactual");
  assert.equal(els.bandwidthGroup.hidden, true);
  assert.equal(els.sampleGroup.hidden, true);
  assert.equal(els.viewSelect.options.find((option) => option.value === "density").disabled, true);
  assert.deepEqual(viewer.buildPlotRequests()[0].filenameCandidates, [paper]);
  assert.equal(imageUrls.at(-1), `cdf/counterfactuals/cdf_study/${paper}`);

  // Switching datasets preserves a valid CDF selection, then permits density again.
  const snapshot = viewer.selectionSnapshot();
  state.datasetIndex = 1;
  await viewer.loadSelectedDataset(snapshot);
  assert.equal(imageUrls.at(-1), `full/counterfactuals/cdf_study/${paper}`);
  assert.equal(els.viewSelect.options.find((option) => option.value === "density").disabled, false);
  els.viewSelect.listeners.change({target: {value: "density"}});
  assert.equal(state.viewMode, "density");
  assert.equal(state.scenarioIds[state.scenarioIndex], "hetero_winner");
  assert.equal(els.bandwidthGroup.hidden, false);
  assert.equal(imageUrls.at(-1), "full/density_plots/density_hetero_winner_type_1_L500_bw1.png");

  // The normal Counterfactuals view selector finds the current paper figure.
  els.viewSelect.listeners.change({target: {value: "counterfactual"}});
  assert.equal(imageUrls.at(-1), `full/counterfactuals/cdf_study/${paper}`);
  assert.equal(els.bandwidthGroup.hidden, true);
  assert.equal(viewer.buildFileIndexFromManifest({...manifest, cdf_counterfactual_plots: [oldFigure]}).cdfCounterfactualPlot, oldFigure);
})().catch((error) => { console.error(error); process.exitCode = 1; });
'''
    result = subprocess.run(
        [node, "-e", "const SOURCE = " + json.dumps(source) + ";\n" + harness],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
