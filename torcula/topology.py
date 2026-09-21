"""Persistent homology of the sinus union.

These three measures are computed on the binary mask, not on the graph, so
they do not depend on which centreline extractor is used. The filtration is
the sub-level filtration of the negative Euclidean distance transform on a
cubical complex, which is the standard way to read "how thick and how
connected is this solid" out of a voxel mask.

A caveat worth repeating, because it is what the paper found: the mask is
produced automatically, so these summaries respond to its roughness and
extent. They behave as channel-complexity indices rather than as topological
descriptors of the anatomy itself, and in the paper's cohort they did not
isolate the circular phenotype.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import zoom

GRID = 48  # longest axis is resampled to this many voxels before filtration


def _diagram_stats(intervals, prefix: str) -> dict:
    out = {f"{prefix}_n": 0.0, f"{prefix}_sum": 0.0, f"{prefix}_max": 0.0,
           f"{prefix}_mean": 0.0}
    if len(intervals) == 0:
        return out
    persistence = intervals[:, 1] - intervals[:, 0]
    persistence = persistence[np.isfinite(persistence)]
    if len(persistence) == 0:
        return out
    out[f"{prefix}_n"] = float(len(persistence))
    out[f"{prefix}_sum"] = float(persistence.sum())
    out[f"{prefix}_max"] = float(persistence.max())
    out[f"{prefix}_mean"] = float(persistence.mean())
    return out


def persistence_measures(union: np.ndarray, grid: int = GRID) -> dict:
    """Return ``tda_H0_*`` and ``tda_H1_*`` summaries for one cropped mask.

    Only ``tda_H1_n``, ``tda_H1_sum`` and ``tda_H0_mean`` enter the panel; the
    rest are returned because they cost nothing and are useful when checking a
    case by hand.
    """
    import gudhi  # imported here so the rest of the package works without it

    if union.sum() < 40:
        return {"tda_valid": 0.0}
    scale = grid / max(union.shape)
    small = zoom(union.astype(float), scale, order=0) > 0.5
    edt = ndimage.distance_transform_edt(small).astype(float)
    complex_ = gudhi.CubicalComplex(top_dimensional_cells=(-edt))
    complex_.compute_persistence()
    out = {"tda_valid": 1.0}
    out.update(_diagram_stats(complex_.persistence_intervals_in_dimension(0), "tda_H0"))
    out.update(_diagram_stats(complex_.persistence_intervals_in_dimension(1), "tda_H1"))
    return out
