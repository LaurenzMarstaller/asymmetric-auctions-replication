from __future__ import annotations

"""Safe, local persistence for seed-level simulation results."""

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np

from .provenance import implementation_provenance


RAW_BATCH_SCHEMA_VERSION = 1
RUN_MANIFEST_SCHEMA_VERSION = 2
RUN_MANIFEST_FILENAME = "run_manifest.json"


class RawBatchError(RuntimeError):
    """Raised when a raw batch is incomplete or incompatible."""


class RunManifestError(RuntimeError):
    """Raised when a raw-data directory has incompatible run metadata."""


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Raw-batch metadata contains unsupported type: {type(value).__name__}")


def configuration_hash(configuration: dict) -> str:
    canonical = json.dumps(
        _json_compatible(configuration), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_run_manifest(
    *,
    run_id: str,
    code_commit: str,
    configuration: dict,
    status: str = "configured",
) -> dict:
    """Create the serializable description stored beside a run's raw batches."""
    if not run_id or not str(run_id).strip():
        raise ValueError("run_id must be non-empty.")
    if status not in {"configured", "computing", "complete"}:
        raise ValueError(f"Unsupported run status: {status!r}")
    normalized = _json_compatible(configuration)
    provenance = implementation_provenance()
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": str(run_id),
        "code_commit": str(code_commit),
        "configuration_hash": configuration_hash(normalized),
        "status": status,
        "configuration": normalized,
        "producing_provenance": provenance,
        "producing_fingerprint": configuration_hash({
            "configuration": normalized, "implementation": provenance,
        }),
    }


def write_run_manifest(raw_root: Path | str, manifest: dict) -> Path:
    """Atomically create or update a compatible run manifest."""
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / RUN_MANIFEST_FILENAME
    payload = dict(manifest)
    if int(payload.get("schema_version", -1)) != RUN_MANIFEST_SCHEMA_VERSION:
        raise RunManifestError("Run manifest has an unsupported schema version.")
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        raise RunManifestError("Run manifest configuration must be a dictionary.")
    expected_hash = configuration_hash(configuration)
    if payload.get("configuration_hash") != expected_hash:
        raise RunManifestError("Run manifest configuration hash is invalid.")
    expected_producer = configuration_hash({"configuration": configuration,
                                           "implementation": payload.get("producing_provenance")})
    if payload.get("producing_fingerprint") != expected_producer:
        raise RunManifestError("Run manifest producing fingerprint is invalid.")
    if path.exists():
        existing = read_run_manifest(root)
        if existing["configuration_hash"] != expected_hash:
            raise RunManifestError(
                f"Raw directory {root} already belongs to a different simulation configuration."
            )
        if existing.get("run_id") != payload.get("run_id"):
            raise RunManifestError(f"Raw directory {root} already belongs to another run ID.")
        if existing.get("producing_fingerprint") != payload.get("producing_fingerprint"):
            raise RunManifestError(
                f"Raw directory {root} has a different producing implementation; "
                "use a new run ID/directory for recomputation."
            )
        # Git labels are descriptive, not a requirement for running or resuming
        # byte-identical scientific code. Preserve the original producer label.
        payload["code_commit"] = existing.get("code_commit", "unversioned")

    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".run-manifest-", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return path


def read_run_manifest(raw_root: Path | str) -> dict:
    path = Path(raw_root) / RUN_MANIFEST_FILENAME
    if not path.is_file():
        raise RunManifestError(f"Run manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunManifestError(f"Run manifest could not be read: {path}") from exc
    if not isinstance(payload, dict):
        raise RunManifestError("Run manifest must be a JSON object.")
    if int(payload.get("schema_version", -1)) not in {1, RUN_MANIFEST_SCHEMA_VERSION}:
        raise RunManifestError("Run manifest has an unsupported schema version.")
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        raise RunManifestError("Run manifest configuration must be a dictionary.")
    if payload.get("configuration_hash") != configuration_hash(configuration):
        raise RunManifestError("Run manifest configuration hash is invalid.")
    if payload.get("schema_version") == RUN_MANIFEST_SCHEMA_VERSION:
        expected = configuration_hash({"configuration": configuration,
                                       "implementation": payload.get("producing_provenance")})
        if payload.get("producing_fingerprint") != expected:
            raise RunManifestError("Run manifest producing fingerprint is invalid.")
    return payload


def write_analysis_manifest(raw_root: Path | str, *, code_commit: str = "unknown") -> Path:
    """Record the analyzing implementation without rewriting producer identity."""
    producer = read_run_manifest(raw_root)
    provenance = implementation_provenance()
    payload = {"schema_version": 1, "run_id": producer["run_id"],
               "producing_fingerprint": producer.get("producing_fingerprint"),
               "producing_code_commit": producer["code_commit"],
               "analysis_code_commit": str(code_commit),
               "analysis_provenance": provenance}
    folder = Path(raw_root) / "analyses"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"analysis-{configuration_hash(payload)}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def resolve_calculation_manifest(directory: Path | str, configuration: dict,
                                 implementation: dict, *, compute_missing: bool) -> str:
    """Bind seed batches to immutable settings and producing source bytes.

    Read-only analysis checks scientific settings, uses the stored producing
    fingerprint, and writes a separate analysis record. It never adopts the
    current source identity as the producer of already saved results.
    """
    directory = Path(directory)
    path = directory / "calculation_manifest.json"
    setting_hash = configuration_hash(configuration)
    fingerprint = configuration_hash({"configuration": configuration,
                                      "implementation": implementation})
    requested = {"schema_version": 1, "configuration": configuration,
                 "configuration_hash": setting_hash,
                 "producing_provenance": implementation,
                 "producing_fingerprint": fingerprint}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved_fingerprint = configuration_hash({"configuration": saved.get("configuration"),
                                               "implementation": saved.get("producing_provenance")})
        if (saved.get("schema_version") != 1 or
                saved.get("producing_fingerprint") != saved_fingerprint or
                saved.get("configuration_hash") != configuration_hash(saved.get("configuration", {}))):
            raise RawBatchError(f"Invalid producing manifest: {path}")
        if saved["configuration_hash"] != setting_hash:
            raise RawBatchError(f"Different scientific configuration for raw batches in {directory}.")
        if compute_missing and saved_fingerprint != fingerprint:
            raise RawBatchError(f"Different producing implementation for raw batches in {directory}; use a new directory.")
        if not compute_missing:
            analysis = {"producing_fingerprint": saved_fingerprint,
                        "analysis_provenance": implementation}
            analyses = directory / "analyses"
            analyses.mkdir(exist_ok=True)
            (analyses / f"analysis-{configuration_hash(analysis)}.json").write_text(
                json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return saved_fingerprint
    if not compute_missing or any(directory.glob("*.npz")):
        raise RawBatchError(f"Raw batches lack an authenticated producing manifest: {path}; recompute in a new directory.")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(requested, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return fingerprint


def update_run_manifest_status(raw_root: Path | str, status: str) -> Path:
    manifest = read_run_manifest(raw_root)
    if status not in {"configured", "computing", "complete"}:
        raise ValueError(f"Unsupported run status: {status!r}")
    manifest["status"] = status
    return write_run_manifest(raw_root, manifest)


def raw_batch_relative_path(prefix: str, seeds: Iterable[int]) -> Path:
    seed_values = [int(seed) for seed in seeds]
    if not seed_values:
        raise ValueError("A raw batch must contain at least one seed.")
    prefix_path = PurePosixPath(str(prefix).strip("/"))
    if prefix_path.is_absolute() or ".." in prefix_path.parts:
        raise ValueError("Raw-batch prefix must be a relative path without '..'.")
    digest = hashlib.sha256(",".join(map(str, seed_values)).encode("utf-8")).hexdigest()[:12]
    filename = f"seeds-{seed_values[0]:08d}-{seed_values[-1]:08d}-{digest}.npz"
    return Path(prefix_path.as_posix()) / filename


def serialize_run_outputs(run_outputs: Iterable[dict], *, run_configuration_hash: str) -> bytes:
    outputs = sorted((dict(item) for item in run_outputs), key=lambda item: int(item["seed"]))
    if not outputs:
        raise ValueError("Cannot serialize an empty raw batch.")
    seeds = np.asarray([int(item["seed"]) for item in outputs], dtype=np.int64)
    if np.unique(seeds).size != seeds.size:
        raise ValueError("Raw batch contains duplicate seeds.")
    try:
        x_values = np.stack([np.asarray(item["x"], dtype=float) for item in outputs])
        y_values = np.stack([np.asarray(item["y"], dtype=float) for item in outputs])
    except ValueError as exc:
        raise ValueError("All grids in one raw batch must have equal shapes.") from exc
    metadata = [
        _json_compatible({key: value for key, value in item.items() if key not in {"seed", "x", "y"}})
        for item in outputs
    ]
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        schema_version=np.asarray(RAW_BATCH_SCHEMA_VERSION, dtype=np.int64),
        configuration_hash=np.asarray(str(run_configuration_hash)),
        seeds=seeds,
        x_values=x_values,
        y_values=y_values,
        metadata_json=np.frombuffer(metadata_bytes, dtype=np.uint8),
    )
    return buffer.getvalue()


def deserialize_run_outputs(
    payload: bytes,
    *,
    expected_configuration_hash: str | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> list[dict]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            required = {"schema_version", "configuration_hash", "seeds", "x_values", "y_values", "metadata_json"}
            missing = required.difference(archive.files)
            if missing:
                raise RawBatchError(f"Raw batch is missing fields: {', '.join(sorted(missing))}")
            schema_version = int(np.asarray(archive["schema_version"]).item())
            stored_hash = str(np.asarray(archive["configuration_hash"]).item())
            seeds = np.asarray(archive["seeds"], dtype=np.int64)
            x_values = np.asarray(archive["x_values"], dtype=float)
            y_values = np.asarray(archive["y_values"], dtype=float)
            metadata_bytes = np.asarray(archive["metadata_json"], dtype=np.uint8).tobytes()
    except RawBatchError:
        raise
    except Exception as exc:
        raise RawBatchError("Raw batch is not a valid safe compressed NumPy archive.") from exc
    if schema_version != RAW_BATCH_SCHEMA_VERSION:
        raise RawBatchError(f"Unsupported raw-batch schema {schema_version}.")
    if expected_configuration_hash is not None and stored_hash != str(expected_configuration_hash):
        raise RawBatchError("Raw batch was produced by a different simulation configuration.")
    if expected_seeds is not None and not np.array_equal(
        seeds, np.asarray([int(seed) for seed in expected_seeds], dtype=np.int64)
    ):
        raise RawBatchError("Raw-batch seeds do not match the requested seeds.")
    if x_values.shape[0] != seeds.size or y_values.shape[0] != seeds.size:
        raise RawBatchError("Raw-batch grids do not match its seed count.")
    try:
        metadata = json.loads(metadata_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RawBatchError("Raw-batch metadata is not valid JSON.") from exc
    if not isinstance(metadata, list) or len(metadata) != seeds.size:
        raise RawBatchError("Raw-batch metadata does not match its seed count.")
    return [
        {
            "seed": int(seed),
            "x": np.array(x_values[index], dtype=float, copy=True),
            "y": np.array(y_values[index], dtype=float, copy=True),
            **metadata[index],
        }
        for index, seed in enumerate(seeds)
    ]


def read_raw_batch(
    path: Path | str,
    *,
    expected_configuration_hash: str | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> list[dict]:
    return deserialize_run_outputs(
        Path(path).read_bytes(),
        expected_configuration_hash=expected_configuration_hash,
        expected_seeds=expected_seeds,
    )


def read_raw_batch_metadata(path: Path | str) -> list[dict]:
    """Read seeds and JSON metadata without materializing the stored curve arrays."""
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            seeds = np.asarray(archive["seeds"], dtype=np.int64)
            metadata_bytes = np.asarray(archive["metadata_json"], dtype=np.uint8).tobytes()
        metadata = json.loads(metadata_bytes.decode("utf-8"))
    except Exception as exc:
        raise RawBatchError(f"Could not read raw-batch metadata from {path}.") from exc
    if not isinstance(metadata, list) or len(metadata) != seeds.size:
        raise RawBatchError(f"Raw-batch metadata count does not match seeds in {path}.")
    return [{"seed": int(seed), **extra} for seed, extra in zip(seeds, metadata)]


def write_raw_batch(path: Path | str, run_outputs: Iterable[dict], *, run_configuration_hash: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_run_outputs(run_outputs, run_configuration_hash=run_configuration_hash)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
