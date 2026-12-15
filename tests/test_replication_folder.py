"""The two-notebook project runs independently and tracks scientific source edits."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from heterogeneous_auctions.replication_reporting import notebook_source_sha256
from heterogeneous_auctions import replication_reporting as reporting


ROOT = Path(__file__).parents[1]


def test_exactly_two_valid_canonical_notebooks():
    paths = [ROOT / 'simulation/simulation.ipynb', ROOT / 'empirical/empirical.ipynb']
    assert not (ROOT / 'simulations').exists()
    assert not (ROOT / 'empirical_illustration').exists()
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        ids = [cell.id for cell in nb.cells]
        assert len(ids) == len(set(ids))
        for cell in nb.cells:
            if cell.cell_type == 'code':
                compile(cell.source, f'{path.name}:{cell.id}', 'exec')
    empirical = nbformat.read(paths[1], as_version=4)
    stages = [c.metadata.replication_stage for c in empirical.cells]
    boundary = stages.index('analysis')
    assert set(stages[:boundary]) == {'preparation'}
    assert set(stages[boundary:]) == {'analysis'}


def test_autosaved_outputs_do_not_change_source_identity(tmp_path):
    path = tmp_path / 'notebook.ipynb'
    notebook = {'cells': [{'id': 'first', 'cell_type': 'code', 'source': ['x = 1\n'],
                           'outputs': [], 'execution_count': None}]}
    path.write_text(json.dumps(notebook))
    original = notebook_source_sha256(path)
    notebook['cells'][0].update(outputs=[{'output_type': 'stream', 'text': 'computed result'}], execution_count=42)
    notebook['metadata'] = {'widgets': {'display_state': 'changed'}}
    path.write_text(json.dumps(notebook))
    assert notebook_source_sha256(path) == original
    notebook['cells'][0]['source'] = ['x = 2\n']
    path.write_text(json.dumps(notebook))
    assert notebook_source_sha256(path) != original


@pytest.mark.parametrize('change', ['reorder', 'markdown', 'id'])
def test_cell_order_and_source_edits_change_identity(tmp_path, change):
    notebook = {'cells': [{'id': 'a', 'cell_type': 'code', 'source': ['x = 1']},
                          {'id': 'b', 'cell_type': 'markdown', 'source': ['Design definition']}]}
    path = tmp_path / 'notebook.ipynb'
    path.write_text(json.dumps(notebook))
    original = notebook_source_sha256(path)
    changed = copy.deepcopy(notebook)
    if change == 'reorder':
        changed['cells'].reverse()
    elif change == 'markdown':
        changed['cells'][1]['source'] = ['Changed design definition']
    else:
        changed['cells'][0]['id'] = 'other-id'
    path.write_text(json.dumps(changed))
    assert notebook_source_sha256(path) != original


@pytest.mark.parametrize('notebook,cell_id', [
    ('simulation/simulation.ipynb', 'setup-imports'),
    ('empirical/empirical.ipynb', 'preparation-setup'),
    ('empirical/empirical.ipynb', 'analysis-setup'),
])
@pytest.mark.parametrize('foreign_state', ['path_precedence', 'cached_package', 'cached_submodule'])
def test_notebook_setup_binds_its_own_package(tmp_path, notebook, cell_id, foreign_state):
    foreign = tmp_path / 'foreign'
    package = foreign / 'heterogeneous_auctions'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('ORIGIN = "foreign"\n')
    source = next(''.join(c['source']) for c in json.loads((ROOT / notebook).read_text())['cells']
                  if c['id'] == cell_id)
    driver = r'''
import json, sys, types
from pathlib import Path
root, foreign, state, source = json.loads(sys.argv[1])
sys.path[:] = [foreign, str(Path(root) / 'src'), *sys.path]
if state == 'cached_package':
    import heterogeneous_auctions
elif state == 'cached_submodule':
    module = types.ModuleType('heterogeneous_auctions.stale')
    module.__file__ = str(Path(foreign) / 'heterogeneous_auctions/stale.py')
    sys.modules[module.__name__] = module
scope = {'get_ipython': lambda: types.SimpleNamespace(run_line_magic=lambda *a: None)}
try:
    exec(compile(source, 'notebook-setup', 'exec'), scope)
except RuntimeError as error:
    assert state != 'path_precedence', error
    assert 'Restart the kernel' in str(error), error
else:
    assert state == 'path_precedence', 'A foreign cached module was accepted'
    import heterogeneous_auctions
    assert Path(heterogeneous_auctions.__file__).resolve().is_relative_to(Path(root) / 'src')
'''
    subprocess.run([sys.executable, '-c', driver,
                    json.dumps([str(ROOT), str(foreign), foreign_state, source])],
                   cwd=ROOT, check=True, capture_output=True, text=True)


@pytest.mark.parametrize('basis', ['execution', 'reviewed_conversion'])
@pytest.mark.parametrize('change', ['none', 'autosave', 'code', 'markdown', 'id', 'order', 'missing'])
def test_assembly_binds_simulation_notebook_cells(tmp_path, basis, change):
    project = tmp_path / 'project'
    notebook = project / 'simulation/simulation.ipynb'
    notebook.parent.mkdir(parents=True)
    nb = {'cells': [{'id': 'design', 'cell_type': 'code', 'source': ['VALUE_MIN = .05']},
                    {'id': 'notes', 'cell_type': 'markdown', 'source': ['Design notes']}]}
    notebook.write_text(json.dumps(nb))
    identity = {'path': 'simulation/simulation.ipynb', 'hash_kind': 'cells-v1',
                'sha256': notebook_source_sha256(notebook)}
    analysis = project / 'outputs/runs/reference/analysis'
    raw = project / 'outputs/simulation_runtime/raw/runs/reference/run_manifest.json'
    raw.parent.mkdir(parents=True)
    manifest = {'run_id': 'reference', 'configuration': {}}
    if basis == 'execution':
        manifest['configuration']['notebook_source'] = identity
    raw.write_text(json.dumps(manifest))
    receipt = {'kind': 'reviewed_reference_conversion', 'run_id': 'reference',
               'run_manifest_sha256': reporting._hash(raw), 'notebook_source': identity}
    (notebook.parent / 'reference-source-review.json').write_text(json.dumps(receipt))
    if change == 'autosave':
        nb['cells'][0].update(outputs=[{'text': 'new output'}], execution_count=9)
        nb['metadata'] = {'widgets': 'changed'}
    elif change == 'code':
        nb['cells'][0]['source'] = ['VALUE_MIN = .15']
    elif change == 'markdown':
        nb['cells'][1]['source'] = ['Changed design notes']
    elif change == 'id':
        nb['cells'][0]['id'] = 'another-design'
    elif change == 'order':
        nb['cells'].reverse()
    notebook.write_text(json.dumps(nb))
    if change == 'missing':
        notebook.unlink()
    check = reporting._Checks('')
    reporting._simulation_notebook_check(check, analysis, project_root=project)
    assert check.checks[-1]['status'] == ('pass' if change in {'none', 'autosave'} else 'mismatch')
    if basis == 'reviewed_conversion' and change == 'none':
        raw.write_text(json.dumps({**manifest, 'status': 'modified'}))
        check = reporting._Checks('')
        reporting._simulation_notebook_check(check, analysis, project_root=project)
        assert check.checks[-1]['status'] == 'mismatch'
