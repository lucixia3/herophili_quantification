"""Anchoring and cropping the confluence out of a whole-head sinus mask.

The segmentation covers the whole head, so the analysis is anchored and
cropped before anything is measured. The anchor is the occipital apex of the
superior sagittal sinus: the mean of the 15 lowest posterior SSS voxels. When
the SSS label is too small to trust (under 2000 voxels), the anchor falls back
to the lowest straight-sinus voxels instead, and the fallback is recorded so
it can be audited.
"""
from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage

from .labels import (HALF_MM, L_SSS, L_STRAIGHT, L_TRANS, MIN_VOX_CROP,
                     MIN_VOX_CROP_TRANS, MIN_VOX_FULL)


@dataclass
class Crop:
    """The cropped confluence, ready for graph extraction."""
    union: np.ndarray       # bool, the three sinuses merged
    labels: np.ndarray      # uint8, the three sinus labels kept separate
    spacing: np.ndarray     # mm per voxel, (3,)
    confluence: np.ndarray  # anchor position in cropped voxel coordinates
    anchor_mode: float      # 1 = SSS apex, 2 = straight-sinus fallback, 0 = centroid
    origin: np.ndarray      # lower corner of the crop in the original volume


def keep_large(mask: np.ndarray, min_vox: int) -> np.ndarray:
    """Keep every connected component of at least ``min_vox`` voxels.

    If no component reaches the threshold, the largest one is kept, so the
    function never returns an empty mask for a non-empty input.
    """
    if not mask.any():
        return mask
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum_labels(mask, lab, range(1, n + 1))
    keep = np.where(sizes >= min_vox)[0] + 1
    if len(keep) == 0:
        keep = [int(np.argmax(sizes)) + 1]
    return np.isin(lab, keep)


def largest_component(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum_labels(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _lowest_point(mask: np.ndarray, k: int = 15, posterior_only: bool = False):
    """Mean of the ``k`` most inferior voxels, optionally restricted to the
    posterior half of the structure."""
    idx = np.argwhere(mask)
    if not len(idx):
        return None
    if posterior_only and len(idx) > 50:
        y_median = np.median(idx[:, 1])
        posterior = idx[idx[:, 1] <= y_median]
        if len(posterior) >= 20:
            idx = posterior
    order = np.argsort(idx[:, 2])
    return idx[order[:min(k, len(idx))]].mean(0)


def anchor(m_straight: np.ndarray, m_sss: np.ndarray, union: np.ndarray):
    """Locate the confluence. Returns (position, mode).

    mode is 1 for the SSS occipital apex, 2 for the straight-sinus fallback
    and 0 for the centroid of the union, which only happens when both labels
    are missing.
    """
    p_sss = _lowest_point(m_sss, posterior_only=True)
    p_straight = _lowest_point(m_straight)
    sss_trustworthy = int(m_sss.sum()) >= 2000
    if p_sss is not None and sss_trustworthy:
        return p_sss, 1.0
    if p_straight is not None:
        return p_straight, 2.0
    if p_sss is not None:
        return p_sss, 1.0
    return np.array(ndimage.center_of_mass(union)), 0.0


def crop_from_array(seg: np.ndarray, spacing, half_mm: float = HALF_MM):
    """Anchor and crop a label array. Returns a :class:`Crop` or ``None``."""
    spacing = np.abs(np.asarray(spacing, float))
    m_straight = keep_large(seg == L_STRAIGHT, MIN_VOX_FULL)
    m_sss = keep_large(seg == L_SSS, MIN_VOX_FULL)
    m_trans = largest_component(seg == L_TRANS)
    union_full = m_straight | m_sss | m_trans
    if int(union_full.sum()) < 50:
        return None

    centre, mode = anchor(m_straight, m_sss, union_full)
    half_vox = np.ceil(half_mm / spacing).astype(int)
    lo = np.maximum(centre.astype(int) - half_vox, 0)
    hi = np.minimum(centre.astype(int) + half_vox + 1, np.array(seg.shape))
    box = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    seg_c = seg[box]

    m2 = keep_large(seg_c == L_STRAIGHT, MIN_VOX_CROP)
    m5 = keep_large(seg_c == L_SSS, MIN_VOX_CROP)
    m6 = keep_large(seg_c == L_TRANS, MIN_VOX_CROP_TRANS)
    union = m2 | m5 | m6
    if union.sum() < 50:
        return None

    labels = np.zeros(seg_c.shape, dtype=np.uint8)
    labels[m2] = L_STRAIGHT
    labels[m5] = L_SSS
    labels[m6] = L_TRANS
    return Crop(union=union, labels=labels, spacing=spacing,
                confluence=centre - lo, anchor_mode=mode, origin=lo)


def crop_from_nifti(path, half_mm: float = HALF_MM):
    """Read a NIfTI segmentation, reorient to canonical axes, anchor and crop."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    seg = np.asarray(img.dataobj)
    spacing = np.abs(np.array(img.header.get_zooms()[:3], float))
    return crop_from_array(seg, spacing, half_mm=half_mm)


def save_crop_nifti(crop: Crop, path) -> None:
    """Write the cropped union as a binary NIfTI for VesselGraphCreator.

    The affine is a plain diagonal of the voxel spacing, because
    VesselGraphCreator works in the volume's own millimetre frame and the
    measures are all relative to the confluence inside that frame.
    """
    affine = np.diag([crop.spacing[0], crop.spacing[1], crop.spacing[2], 1.0])
    nib.save(nib.Nifti1Image(crop.union.astype(np.uint8), affine), str(path))
