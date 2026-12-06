"""Content fingerprints for a reproducible AutoFlow training run."""

import hashlib
import sys
from importlib.metadata import version
from pathlib import Path


SOURCE = Path(__file__).resolve().parent


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def engine_fingerprint():
    digest = hashlib.sha256()
    for name in ("datasets.py", "features.py", "training.py"):
        digest.update((SOURCE / name).read_bytes())
    return digest.hexdigest()


def provenance(run, dataset_path):
    return {
        "run_id": run["id"],
        "dataset_id": run["dataset_id"],
        "dataset_sha256": fingerprint(dataset_path),
        "engine_sha256": engine_fingerprint(),
        "python": ".".join(map(str, sys.version_info[:3])),
        "versions": {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "optuna", "scipy")},
    }
