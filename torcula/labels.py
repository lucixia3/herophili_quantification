"""Label constants and phenotype names shared across the pipeline.

The segmentation model writes one integer label per structure. Only three of
them are used here; everything else in the volume is ignored.
"""
from __future__ import annotations

# Segmentation label values in the input mask.
L_STRAIGHT = 2   # straight sinus
L_SSS = 5        # superior sagittal sinus
L_TRANS = 6      # transverse sinuses (both sides, one label)

SINUS_LABELS = (L_STRAIGHT, L_SSS, L_TRANS)

# Reference-standard phenotype codes.
PHENOTYPES = {
    1: "confluent",
    2: "SSS_divergent",
    3: "SS_divergent",
    4: "circular",
    5: "trifurcated",
}

# The binary target used in the paper: structurally atypical anatomy.
VARIANT = {2, 4, 5}
COMMON = {1, 3}

# The three-group mechanism recoding.
MECHANISM = {1: "confluent", 2: "divergent", 3: "divergent",
             4: "complex", 5: "complex"}

# Geometry of the analysis region.
HALF_MM = 35.0          # half-width of the cube centred on the confluence
SHELL_MM = (4.0, 25.0)  # band used to estimate the direction of each limb
PROXIMAL_MM = 8.0       # band used to estimate proximal calibre

# Minimum connected-component sizes, in voxels, applied after cropping.
MIN_VOX_FULL = 60
MIN_VOX_CROP = 40
MIN_VOX_CROP_TRANS = 100
