"""Paths and settings, read from a YAML file or the environment.

Nothing in this package hard-codes a path. Copy ``config.example.yaml`` to
``config.yaml``, point it at your own data, and every script picks it up.
Environment variables override the file, which is convenient on a cluster.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DEFAULT_CONFIG = Path("config.yaml")


@dataclass
class Config:
    segmentations: Path = Path("data/segmentations")
    """Directory of NIfTI sinus segmentations, one per case, named <pid>.nii.gz."""

    labels_csv: Path = Path("data/labels.csv")
    """Reference standard: columns pid and label_gt (phenotype code 1 to 5)."""

    work: Path = Path("work")
    """Scratch directory. One subdirectory per case, holding the Voreen run."""

    results: Path = Path("results")
    """Where tables, figures and cached fold scores are written."""

    voreentool: Path = Path("/opt/voreen/voreentool")
    """The voreentool binary (voreentool.exe on Windows)."""

    workspace: Path = Path("voreen/vesselgraph_workspace.vws")
    """The VesselGraphCreator workspace template shipped with this repository."""

    half_mm: float = 35.0
    """Half-width of the analysis cube centred on the confluence."""

    seed: int = 42
    jobs: int = 1
    voreen_timeout: int = 300
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path=None) -> "Config":
        path = Path(path) if path else DEFAULT_CONFIG
        values: dict = {}
        if path.exists():
            if yaml is None:  # pragma: no cover
                raise ImportError("pyyaml is required to read a config file")
            values = yaml.safe_load(path.read_text()) or {}
        for key in ("segmentations", "labels_csv", "work", "results",
                    "voreentool", "workspace"):
            env = os.environ.get(f"TORCULA_{key.upper()}")
            if env:
                values[key] = env
        known = {f: values[f] for f in cls.__dataclass_fields__ if f in values}
        for key in ("segmentations", "labels_csv", "work", "results",
                    "voreentool", "workspace"):
            if key in known:
                known[key] = Path(known[key]).expanduser()
        cfg = cls(**known)
        cfg.extra = {k: v for k, v in values.items() if k not in cls.__dataclass_fields__}
        return cfg

    def ensure_dirs(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)
