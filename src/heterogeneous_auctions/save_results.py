"""Save figures, tables and labeled numbers calculated in the notebooks."""
import html
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

def select_result(frame, **values):
    for column, value in values.items():
        frame = frame.loc[frame[column].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one result for {values}; found {len(frame)}")
    return frame.iloc[0]


class Results:
    def __init__(self, source, output):
        self.source, self.output = Path(source), Path(output)
        self.numbers, self.files = [], []
        self.output.mkdir(parents=True, exist_ok=True)
        # A failed rerun must not leave an old index claiming completion.
        (self.output / "results.html").unlink(missing_ok=True)

    def read(self, name):
        path = self.source / name
        return json.loads(path.read_text()) if path.suffix == ".json" else pd.read_csv(path)

    def number(self, location, quantity, group, value, source, decimals=0, calculation=""):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite reported number: {location}, {quantity}, {group}")
        self.numbers.append(dict(paper_location=location, quantity=quantity, group=group, value=value,
                                 displayed_value=f"{value:,.{decimals}f}", source=source, calculation=calculation))

    def table(self, name, title, frame):
        frame.to_csv(self.output / name, index=False)
        self.files.append(dict(file=name, description=title))

    def figures(self, mapping, folders, *, include_densities=False):
        paths = sorted({p for folder in folders for ext in ("*.png", "*.pdf")
                        for p in (self.source / folder).glob(ext)})
        by_name = {}
        for path in paths:
            if path.name in by_name:
                raise ValueError(f"Ambiguous figure filename: {path.name}")
            by_name[path.name] = path
        missing = set(mapping) - by_name.keys()
        if missing:
            raise FileNotFoundError(f"Required figures missing: {sorted(missing)}")
        for name, path in by_name.items():
            if name not in mapping and not (include_densities and path.parent.name == "density_plots"):
                continue
            destination, title = mapping.get(name, (name, "Additional result: " + path.stem.replace("_", " ")))
            shutil.copyfile(path, self.output / destination)
            self.files.append(dict(file=destination, description=title))

    def estimates(self, names):
        folder = self.output / "estimates"
        folder.mkdir(exist_ok=True)
        for name in names:
            path = self.source / name
            shutil.copyfile(path, folder / path.name)
            self.files.append(dict(file="estimates/" + path.name,
                                  description="Numerical estimates: " + path.stem.replace("_", " ")))

    def finish(self, title):
        frame = pd.DataFrame(self.numbers)
        self.table("numbers.csv", "Numbers reported in the text and tables, with their calculations", frame)
        pd.DataFrame(self.files).sort_values("file").to_csv(self.output / "files.csv", index=False)
        links = "\n".join(f'<li><a href="{html.escape(r["file"], quote=True)}">{html.escape(r["file"])}</a>: '
                          f'{html.escape(r["description"])}</li>' for r in sorted(self.files, key=lambda x: x["file"]))
        display = frame.drop(columns=["value"]).rename(columns=lambda c: c.replace("_", " "))
        page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                f'<title>{html.escape(title)}</title><style>body{{font:16px system-ui;margin:2rem}}'
                'table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:.4rem;text-align:left}'
                'li{margin:.4rem 0}</style>'
                f'<h1>{html.escape(title)}</h1><p>Figures and tables are numbered as in the paper. '
                'numbers.csv contains full-precision values alongside the rounded display values. '
                'Use browser Find to locate a number or quantity.</p>'
                f'<h2>Files</h2><ul>{links}</ul><h2>Reported numbers</h2>{display.to_html(index=False, escape=True)}</html>\n')
        (self.output / "results.html").write_text(page)
        print(f"Results: {self.output / 'results.html'}", flush=True)
        return self.output / "results.html"

