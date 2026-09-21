"""Digital phantoms: confluences of known geometry.

Two uses. First, they let anyone run the whole pipeline without patient data,
which is what ``examples/run_synthetic_demo.py`` does. Second, they are how
the extraction was validated in the paper: no ground truth exists for the
true sub-millimetre geometry of a real confluence, so the observability
limits come from geometry we commanded ourselves.

Conventions, which must match what the rest of the pipeline expects:

* uint8 label map, labels 2 (straight sinus), 5 (SSS), 6 (transverse).
* Isotropic diagonal affine ``diag(s, s, s, 1)``. nibabel reads that as
  canonical RAS directly, so axis 0 is x (right positive), axis 1 is y
  (anterior positive) and axis 2 is z (superior positive).
* The SSS starts exactly at the confluence and grows towards +z, so its
  lowest point is the confluence. The anchor logic depends on this.
* The left transverse limb is built with a negative x component and the right
  with a positive one, because sides are assigned from x relative to the
  confluence.
"""
from __future__ import annotations

import numpy as np

from .labels import L_SSS, L_STRAIGHT, L_TRANS

DEFAULT_RADIUS_MM = 2.0


def capsule(shape, spacing, a_mm, b_mm, radius_mm) -> np.ndarray:
    """Voxels within ``radius_mm`` of the segment from ``a_mm`` to ``b_mm``."""
    spacing = np.asarray(spacing, float)
    a_mm, b_mm = np.asarray(a_mm, float), np.asarray(b_mm, float)
    pad = radius_mm + 2.0 * spacing.max()
    lo = np.clip(np.floor((np.minimum(a_mm, b_mm) - pad) / spacing).astype(int), 0, None)
    hi = np.minimum(np.ceil((np.maximum(a_mm, b_mm) + pad) / spacing).astype(int) + 1,
                    np.array(shape))
    if np.any(lo >= hi):
        return np.zeros(shape, bool)
    grid = np.meshgrid(*[np.arange(lo[i], hi[i]) for i in range(3)], indexing="ij")
    pts = np.stack(grid, axis=-1).astype(float) * spacing
    ab = b_mm - a_mm
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        dist = np.linalg.norm(pts - a_mm, axis=-1)
    else:
        t = np.clip(((pts - a_mm) @ ab) / denom, 0.0, 1.0)
        dist = np.linalg.norm(pts - (a_mm + t[..., None] * ab), axis=-1)
    out = np.zeros(shape, bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = dist <= radius_mm
    return out


def torus(shape, spacing, centre_mm, ring_radius_mm, tube_radius_mm) -> np.ndarray:
    """A ring in the x-z plane, used for the circular phenotype.

    ``ring_radius_mm`` is the radius of the ring's centreline, so the interior
    diameter of the hole is ``2 * (ring_radius_mm - tube_radius_mm)``.
    """
    spacing = np.asarray(spacing, float)
    centre_mm = np.asarray(centre_mm, float)
    in_plane = ring_radius_mm + tube_radius_mm + 2.0 * spacing.max()
    along_axis = tube_radius_mm + 2.0 * spacing.max()
    extent = np.array([in_plane, along_axis, in_plane])
    lo = np.clip(np.floor((centre_mm - extent) / spacing).astype(int), 0, None)
    hi = np.minimum(np.ceil((centre_mm + extent) / spacing).astype(int) + 1,
                    np.array(shape))
    if np.any(lo >= hi):
        return np.zeros(shape, bool)
    I, J, K = np.meshgrid(*[np.arange(lo[i], hi[i]) for i in range(3)], indexing="ij")
    x = I * spacing[0] - centre_mm[0]
    y = J * spacing[1] - centre_mm[1]
    z = K * spacing[2] - centre_mm[2]
    radial = np.sqrt(x ** 2 + z ** 2)
    out = np.zeros(shape, bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = \
        np.sqrt((radial - ring_radius_mm) ** 2 + y ** 2) <= tube_radius_mm
    return out


def synthetic_confluence(phenotype: str = "confluent", spacing: float = 0.8,
                         radius_mm: float = DEFAULT_RADIUS_MM,
                         separation_mm: float = 0.0,
                         sss_tilt_deg: float = 0.0,
                         ring_diameter_mm: float = 6.0,
                         seed: int | None = None):
    """Build one phantom confluence. Returns ``(labels, spacing_vector)``.

    Parameters
    ----------
    phenotype
        One of confluent, SSS_divergent, SS_divergent, circular, trifurcated.
        The named phenotypes set sensible defaults for the parameters below;
        pass the parameters explicitly to sweep one of them.
    separation_mm
        Distance between the SSS junction and the straight-sinus junction.
        Used for the junction-separation sweep.
    sss_tilt_deg
        Lateral tilt of the SSS. Used for the SSS-divergent sweep.
    ring_diameter_mm
        Interior diameter of the ring, for the circular phenotype.
    """
    spacing_vec = np.array([spacing] * 3, float)
    extent_mm = 115.0
    n = int(np.ceil(extent_mm / spacing))
    shape = (n, n, n)
    centre = np.array([57.5, 50.0, 28.0])  # confluence position, mm

    if phenotype == "SS_divergent" and separation_mm == 0.0:
        separation_mm = 12.0
    if phenotype == "SSS_divergent" and sss_tilt_deg == 0.0:
        sss_tilt_deg = 25.0

    labels = np.zeros(shape, np.uint8)

    # transverse limbs, running left and right and slightly anterior
    trans_l = capsule(shape, spacing_vec, centre,
                      centre + np.array([-32.0, 6.0, -4.0]), radius_mm)
    trans_r = capsule(shape, spacing_vec, centre,
                      centre + np.array([32.0, 6.0, -4.0]), radius_mm)
    transverse = trans_l | trans_r

    # superior sagittal sinus, rising from the confluence, tilted if asked
    # The SSS is deliberately long and slightly wider than the other limbs,
    # as it is in life: the anchor logic trusts it only above 2000 voxels,
    # and a stubby phantom SSS would fall back to the straight sinus.
    tilt = np.radians(sss_tilt_deg)
    sss_tip = centre + np.array([np.sin(tilt) * 62.0, -4.0, np.cos(tilt) * 62.0])
    sss = capsule(shape, spacing_vec, centre, sss_tip, radius_mm * 1.3)

    # straight sinus, descending from anterior-superior, joining either at the
    # confluence or a commanded distance anterior to it
    straight_junction = centre + np.array([0.0, separation_mm, 0.0])
    straight = capsule(shape, spacing_vec, straight_junction,
                       straight_junction + np.array([0.0, 26.0, 14.0]), radius_mm)
    if separation_mm > 0:
        # a short connector so the straight sinus still reaches the confluence
        straight |= capsule(shape, spacing_vec, centre, straight_junction,
                            radius_mm * 0.9)

    if phenotype == "circular":
        ring_radius = ring_diameter_mm / 2.0 + radius_mm
        transverse |= torus(shape, spacing_vec, centre + np.array([0.0, 3.0, 0.0]),
                            ring_radius, radius_mm)
    if phenotype == "trifurcated":
        # an extra outflow channel leaving the confluence inferiorly
        transverse |= capsule(shape, spacing_vec, centre,
                              centre + np.array([6.0, 10.0, -22.0]), radius_mm * 0.8)

    labels[transverse] = L_TRANS
    labels[sss] = L_SSS
    labels[straight] = L_STRAIGHT

    if seed is not None:
        labels = add_boundary_noise(labels, 0.05, np.random.default_rng(seed))
    return labels, spacing_vec


def add_boundary_noise(labels: np.ndarray, fraction: float, rng) -> np.ndarray:
    """Flip a fraction of the one-voxel shell, to imitate segmentation roughness."""
    from scipy import ndimage
    if fraction <= 0:
        return labels
    out = labels.copy()
    mask = labels > 0
    dilated = ndimage.binary_dilation(mask)
    eroded = ndimage.binary_erosion(mask)
    shell = dilated ^ eroded
    idx = np.argwhere(shell)
    if not len(idx):
        return out
    chosen = idx[rng.random(len(idx)) < fraction]
    for i, j, k in chosen:
        if out[i, j, k] > 0:
            out[i, j, k] = 0
        else:
            neighbours = labels[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, max(k - 1, 0):k + 2]
            neighbours = neighbours[neighbours > 0]
            if len(neighbours):
                out[i, j, k] = int(np.bincount(neighbours).argmax())
    return out
