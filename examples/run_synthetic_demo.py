#!/usr/bin/env python3
"""End-to-end demo on synthetic data, so the pipeline can be checked without
any patient imaging.

Builds five phantom confluences, one per phenotype, runs the full pipeline on
them and prints the measures. With ``--no-voreen`` it stops after the crop and
the mask-based measures, which is useful when Voreen is not installed yet.

    python examples/run_synthetic_demo.py --config config.yaml
    python examples/run_synthetic_demo.py --no-voreen
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula import mask, measures, phantoms, topology, voreen     # noqa: E402
from torcula.config import Config                                   # noqa: E402

PHENOTYPES = ["confluent", "SS_divergent", "SSS_divergent", "circular", "trifurcated"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--spacing", type=float, default=0.8)
    ap.add_argument("--no-voreen", action="store_true")
    ap.add_argument("--out", default="results/synthetic_demo.csv")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    work = cfg.work / "synthetic"
    work.mkdir(parents=True, exist_ok=True)

    rows = []
    for phenotype in PHENOTYPES:
        labels, spacing = phantoms.synthetic_confluence(phenotype=phenotype,
                                                        spacing=args.spacing)
        crop = mask.crop_from_array(labels, spacing, half_mm=cfg.half_mm)
        if crop is None:
            print(f"{phenotype}: empty crop"); continue

        row = dict(phenotype=phenotype, spacing=args.spacing,
                   anchor_mode=crop.anchor_mode,
                   crop_voxels=int(crop.union.sum()))
        row.update(topology.persistence_measures(crop.union))

        if not args.no_voreen:
            case_dir = work / phenotype
            volume = case_dir / "vol.nii"
            case_dir.mkdir(parents=True, exist_ok=True)
            mask.save_crop_nifti(crop, volume)
            outputs = voreen.write_workspace(cfg.workspace, case_dir, volume)
            code = voreen.run_voreentool(cfg.voreentool, outputs, case_dir,
                                         timeout=cfg.voreen_timeout)
            graph = voreen.read_vvg(outputs.vvg)
            if graph is None:
                print(f"{phenotype}: voreen returned {code}, no graph. "
                      f"Check the path in your config and see docs/voreen.md.")
            else:
                row.update(measures.panel_from_graph(graph, crop.labels,
                                                     crop.spacing, crop.confluence))
        rows.append(row)
        print(f"{phenotype}: {row.get('crop_voxels')} voxels, "
              f"H1 total persistence {row.get('tda_H1_sum', float('nan')):.2f}")

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    interesting = [c for c in ("phenotype", "tda_H1_sum", "betti1", "sss_lateral_dev",
                               "gap_sss_straight", "graph_endpoints", "degree")
                   if c in table.columns]
    print()
    print(table[interesting].to_string(index=False,
                                       float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
