#!/usr/bin/env python3
"""Step 5: technical validation, phantoms and perturbation.

Two experiments, neither of which needs patient data for the phantom half:

  phantoms      sweep a commanded geometry and find where the pipeline stops
                recovering it, at each of the cohort's native voxel spacings
  perturbation  re-run the whole pipeline on real cases under rotation,
                resampling and one-voxel erosion or dilation, then report
                ICC(1) per measure

    python scripts/04_validate.py phantom --sweep separation
    python scripts/04_validate.py perturbation --pids 1234 5678 --repeats 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula import mask, measures, phantoms, topology, voreen     # noqa: E402
from torcula.config import Config                                   # noqa: E402
from torcula.stats import icc1, koo_li                              # noqa: E402

SWEEPS = {
    "separation": ("separation_mm", [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]),
    "tilt": ("sss_tilt_deg", [0.0, 1.0, 2.75, 5.5, 8.25, 11.0, 16.5, 27.5]),
    "ring": ("ring_diameter_mm", [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0]),
}


def measure_labels(labels, spacing, cfg, case_dir):
    """Crop, run Voreen and compute the panel for an in-memory label array."""
    crop = mask.crop_from_array(labels, spacing, half_mm=cfg.half_mm)
    if crop is None:
        return None
    case_dir.mkdir(parents=True, exist_ok=True)
    volume = case_dir / "vol.nii"
    mask.save_crop_nifti(crop, volume)
    outputs = voreen.write_workspace(cfg.workspace, case_dir, volume)
    if outputs.vvg.exists():
        outputs.vvg.unlink()
    voreen.run_voreentool(cfg.voreentool, outputs, case_dir, timeout=cfg.voreen_timeout)
    graph = voreen.read_vvg(outputs.vvg)
    if graph is None:
        return None
    row = measures.panel_from_graph(graph, crop.labels, crop.spacing, crop.confluence)
    row.update(topology.persistence_measures(crop.union))
    return row


def run_phantom(args, cfg):
    key, values = SWEEPS[args.sweep]
    rows = []
    for spacing in args.spacings:
        for value in values:
            for replicate in range(args.replicates):
                labels, spacing_vec = phantoms.synthetic_confluence(
                    phenotype=args.phenotype, spacing=spacing,
                    seed=1000 + replicate, **{key: value})
                case_dir = cfg.work / "phantom" / f"{args.sweep}_{spacing}_{value}_{replicate}"
                row = measure_labels(labels, spacing_vec, cfg, case_dir)
                rows.append(dict(sweep=args.sweep, commanded=value, spacing=spacing,
                                 replicate=replicate, **(row or {})))
                print(f"  {args.sweep}={value} spacing={spacing} rep={replicate}: "
                      f"{'ok' if row else 'failed'}", flush=True)
    out = cfg.results / f"phantom_{args.sweep}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


def perturb(seg, spacing, family, rng):
    if family == "rotation":
        angles = rng.uniform(-10, 10, 3)
        out = seg
        for axis, angle in zip([(0, 1), (0, 2), (1, 2)], angles):
            out = ndimage.rotate(out, angle, axes=axis, order=0, reshape=False)
        return out, spacing
    if family == "resample":
        target = rng.choice([0.6, 0.8, 1.0])
        factors = spacing / target
        out = ndimage.zoom(seg, factors, order=0)
        return out, np.array([target] * 3)
    if family == "erosion_dilation":
        structure = ndimage.generate_binary_structure(3, 1)
        out = seg.copy()
        for label in np.unique(seg[seg > 0]):
            m = seg == label
            m = (ndimage.binary_erosion(m, structure) if rng.random() < 0.5
                 else ndimage.binary_dilation(m, structure))
            out[seg == label] = 0
            out[m] = label
        return out, spacing
    raise ValueError(family)


def run_perturbation(args, cfg):
    reference = pd.read_csv(cfg.labels_csv)
    reference["pid"] = reference["pid"].astype(str)
    pids = args.pids or reference["pid"].tolist()[:args.n_cases]
    families = ["rotation", "resample", "erosion_dilation"]
    rows = []
    for pid in pids:
        seg_path = cfg.segmentations / f"{pid}.nii.gz"
        if not seg_path.exists():
            continue
        img = nib.as_closest_canonical(nib.load(str(seg_path)))
        seg = np.asarray(img.dataobj)
        spacing = np.abs(np.array(img.header.get_zooms()[:3], float))
        base = measure_labels(seg, spacing, cfg, cfg.work / "perturb" / f"{pid}_baseline")
        if base:
            rows.append(dict(pid=pid, family="baseline", replicate=0, **base))
        for family in families:
            rng = np.random.default_rng(abs(hash((pid, family))) % (2 ** 32))
            for replicate in range(args.repeats):
                seg_p, spacing_p = perturb(seg, spacing, family, rng)
                row = measure_labels(seg_p, spacing_p, cfg,
                                     cfg.work / "perturb" / f"{pid}_{family}_{replicate}")
                if row:
                    rows.append(dict(pid=pid, family=family, replicate=replicate, **row))
        print(f"  {pid} done", flush=True)

    long = pd.DataFrame(rows)
    long.to_csv(cfg.results / "perturbation_long.csv", index=False)

    subset = long[long.family != "baseline"]
    icc_rows = []
    for measure in measures.DETECTOR_MEASURES:
        if measure not in subset.columns:
            continue
        per_family = {f: icc1(subset[subset.family == f], measure) for f in families}
        pooled = icc1(subset, measure)
        icc_rows.append(dict(measure=measure, **per_family, pooled=pooled,
                             rating=koo_li(pooled)))
    icc = pd.DataFrame(icc_rows).sort_values("pooled", ascending=False)
    icc.to_csv(cfg.results / "perturbation_icc.csv", index=False)
    print(icc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["phantom", "perturbation"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--sweep", choices=list(SWEEPS), default="separation")
    ap.add_argument("--phenotype", default="confluent")
    ap.add_argument("--spacings", nargs="*", type=float, default=[0.8])
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--pids", nargs="*", default=None)
    ap.add_argument("--n-cases", type=int, default=15)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.ensure_dirs()
    (run_phantom if args.mode == "phantom" else run_perturbation)(args, cfg)


if __name__ == "__main__":
    main()
