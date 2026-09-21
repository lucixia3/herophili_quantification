#!/usr/bin/env python3
"""Step 1 and 2: anchor, crop, run VesselGraphCreator, compute the panel.

For every segmentation in the cohort this script crops the confluence, writes
the cropped mask for Voreen, runs voreentool, reads the graph back and
computes the 22 measures. A case whose Voreen output already exists is reused,
so the script is safe to interrupt and restart.

    python scripts/01_extract.py --config config.yaml
    python scripts/01_extract.py --pids 1234 5678      # just these cases
    python scripts/01_extract.py --skip-voreen         # reuse existing graphs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula import mask, measures, topology, voreen          # noqa: E402
from torcula.config import Config                              # noqa: E402


def process(pid: str, phenotype, cfg: Config, skip_voreen: bool) -> dict:
    seg_path = cfg.segmentations / f"{pid}.nii.gz"
    if not seg_path.exists():
        return dict(pid=pid, label_gt=phenotype, valid=0, note="no segmentation")

    crop = mask.crop_from_nifti(seg_path, half_mm=cfg.half_mm)
    if crop is None:
        return dict(pid=pid, label_gt=phenotype, valid=0, note="empty crop")

    case_dir = cfg.work / str(pid)
    case_dir.mkdir(parents=True, exist_ok=True)
    volume = case_dir / "vol.nii"
    outputs = voreen.write_workspace(cfg.workspace, case_dir, volume)

    if not outputs.vvg.exists() and not skip_voreen:
        mask.save_crop_nifti(crop, volume)
        code = voreen.run_voreentool(cfg.voreentool, outputs, case_dir,
                                     timeout=cfg.voreen_timeout)
        if not outputs.vvg.exists():
            return dict(pid=pid, label_gt=phenotype, valid=0,
                        note=f"voreen returned {code}, no graph")

    graph = voreen.read_vvg(outputs.vvg)
    if graph is None:
        return dict(pid=pid, label_gt=phenotype, valid=0, note="unreadable graph")

    row = dict(pid=pid, label_gt=phenotype, valid=1, note="ok",
               anchor_mode=crop.anchor_mode)
    row.update(measures.panel_from_graph(graph, crop.labels, crop.spacing,
                                         crop.confluence))
    row.update(topology.persistence_measures(crop.union))
    summary = voreen.graph_summary(outputs.nodes_csv, outputs.edges_csv)
    if summary:
        row.update({f"graph_{k}": v for k, v in summary.items()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--pids", nargs="*", default=None)
    ap.add_argument("--skip-voreen", action="store_true",
                    help="reuse graphs already in the work directory")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.ensure_dirs()
    out_csv = Path(args.out) if args.out else cfg.results / "panel.csv"

    reference = pd.read_csv(cfg.labels_csv)
    reference["pid"] = reference["pid"].astype(str)
    if args.pids:
        reference = reference[reference["pid"].isin([str(p) for p in args.pids])]

    rows = []
    for i, (_, r) in enumerate(reference.iterrows(), start=1):
        row = process(str(r["pid"]), r.get("label_gt"), cfg, args.skip_voreen)
        rows.append(row)
        print(f"[{i}/{len(reference)}] {row['pid']}: {row.get('note')}", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv} ({len(rows)} cases, "
          f"{sum(r.get('valid') == 1 for r in rows)} valid)")


if __name__ == "__main__":
    main()
