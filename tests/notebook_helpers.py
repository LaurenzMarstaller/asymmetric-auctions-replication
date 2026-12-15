"""Read either section of the single empirical notebook for focused cell tests."""
import copy
import json
from pathlib import Path


def empirical_notebook(stage):
    notebook = json.loads((Path(__file__).parents[1] / 'empirical/empirical.ipynb').read_text())
    selected = []
    for cell in notebook['cells']:
        if cell['metadata']['replication_stage'] == {'exploration': 'preparation', 'analysis': 'analysis'}[stage]:
            cell = copy.deepcopy(cell)
            cell['id'] = cell['metadata']['source_cell_id']
            cell['source'] = ''.join(cell['source'])
            selected.append(cell)
    notebook['cells'] = selected
    return notebook
