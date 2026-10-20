#!/usr/bin/env python3
"""Step 3: morphometry by phenotype.

Kruskal-Wallis across the five phenotypes for every measure in the panel,
Benjamini-Hochberg over the whole panel, then Holm-corrected Mann-Whitney U
inside each measure. Writes four CSVs and prints the omnibus table. The fourth holds the
rank-biserial effect of every measure against the confluent reference, with
bootstrap intervals, for every phenotype and whether or not the test passed.

    python scripts/02_describe.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula.config import Config                    # noqa: E402
from torcula.measures import FAMILY, PANEL           # noqa: E402
from torcula.stats import (effects_against_reference,  # noqa: E402
                           panel_statistics)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--panel", default=None)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.ensure_dirs()
    panel_csv = Path(args.panel) if args.panel else cfg.results / "panel.csv"
    df = pd.read_csv(panel_csv)
    df = df[(df["valid"] == 1) & df["label_gt"].between(1, 5)].reset_index(drop=True)

    present = [m for m in PANEL if m in df.columns]
    missing = [m for m in PANEL if m not in df.columns]
    if missing:
        print(f"note: {len(missing)} panel measures absent from the input: "
              f"{', '.join(missing)}")

    omnibus, per_group, posthoc = panel_statistics(df, present)
    omnibus["family"] = omnibus["measure"].map(FAMILY)

    omnibus.to_csv(cfg.results / "descriptive_omnibus.csv", index=False)
    per_group.to_csv(cfg.results / "descriptive_by_phenotype.csv", index=False)
    posthoc.to_csv(cfg.results / "descriptive_posthoc.csv", index=False)

    # Effects against the confluent reference, every measure, every phenotype,
    # significant or not. This is what main-text Figure 3 plots.
    effects = effects_against_reference(df, present, reference=1)
    effects.to_csv(cfg.results / "effects_vs_reference.csv", index=False)

    pd.set_option("display.width", 200)
    print(omnibus[["measure", "family", "n_valid", "H", "p", "eps2", "q_BH"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\n{int((omnibus.q_BH < 0.05).sum())} of {len(omnibus)} measures "
          f"differ at BH-FDR q < 0.05")
    print(f"wrote four CSVs to {cfg.results}")


if __name__ == "__main__":
    main()
