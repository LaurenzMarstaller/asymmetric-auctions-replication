"""Content-based scientific provenance, independent of Git tracking state.

Configuration identities exclude runtime counters and memoized interpolators:
constructor parameters (or an explicit ``scientific_configuration`` mapping)
are the contract for user-defined objects. Source bytes and numeric dependency
versions are recorded separately so saved fits can be analyzed without being
relabeled as having been produced by the analysis implementation.
"""
from __future__ import annotations

import dataclasses
import dis
import functools
import hashlib
import inspect
import json
import platform
import subprocess
import types
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_metadata(root):
    """Best-effort descriptive metadata; Git never authorizes an execution.

    Source hashes identify the actual implementation even in a dirty checkout
    or a directory without Git. Do not inherit an unrelated parent repository.
    """
    root = Path(root).resolve()
    unknown = {"commit": None, "dirty": None}
    try:
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True,
                stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return unknown
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return unknown


def scientific_configuration(value, _seen=None):
    """Describe input parameters without fitting, sampling or invoking factories."""
    seen = set() if _seen is None else _seen
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        data = np.ascontiguousarray(value)
        if data.dtype.hasobject:
            return scientific_configuration(data.tolist(), seen)
        return {"array_dtype": data.dtype.str, "shape": list(data.shape),
                "sha256": hashlib.sha256(data.tobytes()).hexdigest()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): scientific_configuration(v, seen) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [scientific_configuration(v, seen) for v in value]
    if id(value) in seen:
        return {"recursive_type": type(value).__qualname__}
    seen = seen | {id(value)}
    if isinstance(value, functools.partial):
        return {"partial": scientific_configuration(value.func, seen),
                "args": scientific_configuration(value.args, seen),
                "keywords": scientific_configuration(value.keywords, seen)}
    if inspect.ismethod(value):
        return {"method": value.__func__.__qualname__,
                "owner": scientific_configuration(value.__self__, seen)}
    if inspect.isfunction(value):
        # A nonlocal counter written by a factory is runtime instrumentation,
        # not a constructor setting. Read-only closure parameters are inputs.
        written = {i.argval for i in dis.get_instructions(value) if i.opname == "STORE_DEREF"}
        closure = {name: cell.cell_contents for name, cell in zip(
            value.__code__.co_freevars, value.__closure__ or ()) if name not in written}
        constants = [c for c in value.__code__.co_consts
                     if c is None or isinstance(c, (str, int, float, bool, tuple))]
        return {"function": f"{value.__module__}.{value.__qualname__}",
                "defaults": scientific_configuration(value.__defaults__, seen),
                "kwdefaults": scientific_configuration(value.__kwdefaults__, seen),
                "closure": scientific_configuration(closure, seen),
                "constants": scientific_configuration(constants, seen)}
    if inspect.isclass(value):
        return {"class": f"{value.__module__}.{value.__qualname__}"}
    cls = type(value)
    result = {"class": f"{cls.__module__}.{cls.__qualname__}"}
    explicit = getattr(value, "scientific_configuration", None)
    if explicit is not None:
        if not isinstance(explicit, dict):
            raise TypeError("scientific_configuration must be a mapping, not a callable.")
        result["parameters"] = scientific_configuration(explicit, seen)
    elif dataclasses.is_dataclass(value):
        result["parameters"] = {f.name: scientific_configuration(getattr(value, f.name), seen)
                                for f in dataclasses.fields(value)}
    else:
        parameters = inspect.signature(cls).parameters
        result["parameters"] = {name: scientific_configuration(getattr(value, name), seen)
                                for name in parameters if hasattr(value, name)}
    # Nested distributions and accepted equilibrium arrays are also scientific
    # inputs; they cover custom distributions and the actual generating grid.
    for name in ("dgp1", "dgp2", "value_distribution", "solver_settings", "actual_solver_settings"):
        if hasattr(value, name):
            result[name] = scientific_configuration(getattr(value, name), seen)
    if hasattr(value, "_bid_out"):
        result["equilibrium"] = scientific_configuration(value._bid_out, seen)
    return result


def implementation_provenance(*objects, source_root=None):
    """Hash importable package sources, including untracked Python modules.

    Cloud conflict copies and cache files are not imported by this package and
    must not alter its identity. Existing producing manifests stay immutable.
    """
    root = Path(source_root) if source_root is not None else Path(__file__).resolve().parents[1]
    sources = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(root.rglob("*.py"))
               if p.stem.isidentifier()
               and all(part.isidentifier() and part != "__pycache__"
                       for part in p.relative_to(root).parts[:-1])}
    external = {}
    visited = set()

    def collect(obj):
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, functools.partial):
            collect(obj.func)
            for item in (*obj.args, *obj.keywords.values()):
                collect(item)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                collect(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                collect(item)
        elif not isinstance(obj, (str, int, float, bool, np.ndarray, np.generic, types.ModuleType)):
            target = obj if inspect.isfunction(obj) or inspect.isclass(obj) or inspect.ismethod(obj) else type(obj)
            try:
                path = Path(inspect.getfile(target)).resolve()
                if path.is_file() and not path.is_relative_to(root):
                    external[f"{target.__module__}:{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            except (TypeError, OSError):
                pass
            if inspect.isfunction(obj):
                code = obj.__code__
                # Include dynamically supplied implementations without relying
                # on source availability or unstable memory-address reprs.
                external[f"callable:{obj.__module__}.{obj.__qualname__}"] = _digest({
                    "bytecode": code.co_code.hex(), "names": code.co_names,
                    "constants": scientific_configuration(obj)["constants"]})
                for cell in obj.__closure__ or ():
                    collect(cell.cell_contents)
            if not inspect.isclass(obj) and hasattr(obj, "__dict__"):
                for name in ("dgp1", "dgp2", "value_distribution"):
                    collect(getattr(obj, name, None))
                if dataclasses.is_dataclass(obj):
                    for field in dataclasses.fields(obj):
                        collect(getattr(obj, field.name))
    for obj in objects:
        collect(obj)
    return {"schema_version": 1, "source_sha256": sources,
            "external_source_sha256": external,
            "dependencies": {name: version(name) for name in ("numpy", "scipy", "pandas", "statsmodels")},
            "python": platform.python_version()}
