#!/usr/bin/env python3
"""Step 6: the figures in the paper, rebuilt from the result CSVs.

    python scripts/05_figures.py --config config.yaml

Writes PDF and PNG for: morphometry by phenotype, and discrimination and
calibration of the detector. The graph-gallery figure needs the per-case
meshes and is built by ``examples/render_graph_gallery.py`` instead.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
from scipy.stats import mannwhitneyu      # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve  # noqa: E402
from statsmodels.stats.multitest import multipletests                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula.config import Config        # noqa: E402

ORDER = [1, 3, 2, 4, 5]
NAME = {1: "Confluent", 3: "SS-divergent", 2: "SSS-divergent",
        4: "Circular", 5: "Trifurcated"}
# Okabe-Ito, colourblind safe and legible in grayscale
COLOUR = {1: "#0072B2", 3: "#D55E00", 2: "#E69F00", 4: "#CC79A7", 5: "#009E73"}

PANELS = [
    ("sss_lateral_dev", "SSS lateral direction cosine", ""),
    ("straight_lateral_dev", "Straight sinus lateral direction cosine", ""),
    ("gap_sss_straight", "SSS–straight junction separation", "mm"),
    ("ang_sss_straight", "SSS–straight sinus angle", "°"),
    ("tda_H1_sum", "$H_1$ total persistence", "mm"),
    ("dr_io_ratio", "Inflow/outflow area ratio", ""),
]


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def morphometry(df, omnibus, out_dir):
    labels = df["label_gt"].astype(int).values
    omni = omnibus.set_index("measure")
    available = [p for p in PANELS if p[0] in df.columns and p[0] in omni.index]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.0))
    for ax, (measure, title, unit) in zip(axes.ravel(), available):
        values = df[measure].values.astype(float)
        groups = [values[labels == c][~np.isnan(values[labels == c])] for c in ORDER]
        parts = ax.violinplot(groups, positions=range(5), widths=.85, showextrema=False)
        for body, code in zip(parts["bodies"], ORDER):
            body.set_facecolor(COLOUR[code]); body.set_alpha(.25); body.set_edgecolor("none")
        box = ax.boxplot(groups, positions=range(5), widths=.25, showfliers=False,
                         patch_artist=True, medianprops=dict(color="black", lw=1.4),
                         whiskerprops=dict(lw=.8), capprops=dict(lw=.8))
        for patch, code in zip(box["boxes"], ORDER):
            patch.set_facecolor(COLOUR[code]); patch.set_alpha(.75)
            patch.set_edgecolor("black"); patch.set_linewidth(.6)
        rng = np.random.default_rng(0)
        for i, (g, code) in enumerate(zip(groups, ORDER)):
            ax.scatter(i + rng.uniform(-.12, .12, len(g)), g, s=5,
                       color=COLOUR[code], alpha=.5, lw=0, zorder=3)

        pairs, raw = [], []
        for a, b in combinations(ORDER, 2):
            va, vb = values[labels == a], values[labels == b]
            va, vb = va[~np.isnan(va)], vb[~np.isnan(vb)]
            if len(va) < 3 or len(vb) < 3:
                continue
            pairs.append((a, b)); raw.append(mannwhitneyu(va, vb).pvalue)
        adjusted = dict(zip(pairs, multipletests(raw, method="holm")[1])) if raw else {}

        allv = np.concatenate(groups)
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        span = hi - lo if hi > lo else 1.0
        ax.set_ylim(lo - .06 * span, hi + .34 * span)
        step = 0
        for j, code in enumerate(ORDER[1:], start=1):
            p = adjusted.get((1, code), adjusted.get((code, 1), 1.0))
            if p < .05:
                y = hi + .06 * span + step * .09 * span
                ax.plot([0, 0, j, j], [y, y + .02 * span, y + .02 * span, y],
                        lw=.8, color="0.25")
                ax.text(j / 2, y + .025 * span, stars(p), ha="center", va="bottom",
                        fontsize=9, color="0.15")
                step += 1

        row = omni.loc[measure]
        q = row.q_BH
        note = (f"$\\varepsilon^2$={row.eps2:.3f}, "
                + (f"q={q:.3f}" if q >= 1e-3 else "q<0.001")
                + (f"; n={int(row.n_valid)}/{len(df)}" if row.n_valid < len(df) else ""))
        ax.set_title(title + (f"  ({unit})" if unit else ""), fontsize=10, pad=16)
        ax.text(.5, 1.015, note, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8, color="0.35")
        ax.set_xticks(range(5))
        ax.set_xticklabels([NAME[c].replace("-", "-\n") for c in ORDER], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=.4, color="0.9"); ax.set_axisbelow(True)

    counts = " · ".join(f"{NAME[c]} n={int((labels == c).sum())}" for c in ORDER)
    fig.text(.5, .005, counts, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=[0, .022, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_morphometry.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def roc_calibration(npz, out_dir):
    y, p, p_rec = npz["y"], npz["p"], npz["p_recalibrated"]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.1))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, lw=2, color="#0072B2",
               label=f"out-of-fold ROC (AUC {roc_auc_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", lw=.9, color="0.6")
    ax[0].set_xlabel("1 $-$ specificity"); ax[0].set_ylabel("sensitivity")
    ax[0].set_title("a  Discrimination", loc="left", fontsize=11, fontweight="bold")
    ax[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    ax[0].set_aspect("equal"); ax[0].spines[["top", "right"]].set_visible(False)

    def bins(pr, k=6):
        q = np.quantile(pr, np.linspace(0, 1, k + 1)); q[0] -= 1e-9
        idx = np.digitize(pr, q[1:-1])
        return (np.array([pr[idx == i].mean() for i in range(k)]),
                np.array([y[idx == i].mean() for i in range(k)]),
                np.array([(idx == i).sum() for i in range(k)]))

    for pr, colour, label in ((p, "#D55E00", "raw"),
                              (p_rec, "#009E73", "intercept-recalibrated")):
        x, observed, n = bins(pr)
        ax[1].plot(x, observed, "o-", color=colour, lw=1.6, ms=5, label=label)
        for xi, oi, ni in zip(x, observed, n):
            ax[1].annotate(str(ni), (xi, oi), textcoords="offset points",
                           xytext=(0, -11), ha="center", fontsize=6.5, color=colour)
    upper = max(p.max(), p_rec.max()) * 1.05
    ax[1].plot([0, upper], [0, upper], ls="--", lw=.9, color="0.6")
    ax[1].axhline(y.mean(), lw=.8, color="0.8", ls=":")
    ax[1].set_xlabel("predicted probability of a variant confluence")
    ax[1].set_ylabel("observed fraction")
    ax[1].set_title("b  Calibration", loc="left", fontsize=11, fontweight="bold")
    ax[1].text(.02, .97,
               f"Brier: raw {brier_score_loss(y, p):.3f}, "
               f"recalibrated {brier_score_loss(y, p_rec):.3f}\n"
               f"(no-skill reference {y.mean() * (1 - y.mean()):.3f})",
               transform=ax[1].transAxes, va="top", fontsize=8, color="0.3")
    ax[1].legend(loc="lower right", fontsize=8.5, frameon=False)
    ax[1].set_xlim(0, upper); ax[1].set_ylim(0, upper); ax[1].set_aspect("equal")
    ax[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_roc_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    out_dir = cfg.results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(cfg.results / "panel.csv")
    panel = panel[(panel["valid"] == 1) & panel["label_gt"].between(1, 5)]
    omnibus = pd.read_csv(cfg.results / "descriptive_omnibus.csv")
    morphometry(panel.reset_index(drop=True), omnibus, out_dir)
    print(f"wrote {out_dir / 'fig_morphometry.pdf'}")

    oof = cfg.results / "binary_oof.npz"
    if oof.exists():
        roc_calibration(np.load(oof), out_dir)
        print(f"wrote {out_dir / 'fig_roc_calibration.pdf'}")
    else:
        print("no binary_oof.npz yet; run scripts/03_classify.py first")


if __name__ == "__main__":
    main()
