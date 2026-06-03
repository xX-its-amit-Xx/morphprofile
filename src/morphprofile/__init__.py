"""morphprofile — a reproducible ML pipeline for image-based morphological profiling.

Cell Painting-style assays stain cells with a handful of fluorescent dyes,
image them, and use software like CellProfiler to extract hundreds to thousands
of *morphological features* per cell (shape, intensity, texture, ...).
morphprofile takes such a per-cell feature table and runs a reproducible
pipeline: schema validation -> QC -> batch correction -> embedding/visualization
-> group-aware classification with interpretable feature importances.

The package is deliberately import-light at the top level: heavy optional
dependencies (lightgbm, shap, umap-learn, pycytominer) are imported lazily
inside the functions that need them, so ``import morphprofile`` is fast and
works even when the optional 'full' extras are not installed.
"""

from __future__ import annotations

from . import config, io
from .config import Config, load_config

__version__ = "0.1.0"

__all__ = ["__version__", "config", "io", "Config", "load_config"]
