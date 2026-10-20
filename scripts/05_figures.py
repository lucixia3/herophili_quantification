#!/usr/bin/env python3
"""Step 6: the figures in the paper, rebuilt from the result CSVs.

    python scripts/05_figures.py --config config.yaml

Writes PDF and PNG for: the effect grid against the confluent reference,
morphometry by phenotype, and discrimination and calibration of the detector.
The graph-gallery figure needs the per-case meshes and is built by
``examples/render_graph_gallery.py`` instead.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.colors import TwoSlopeNorm   # noqa: E402
from matplotlib.patches import Rectangle     # noqa: E402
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
    ("tda_H1_sum", "$H_1$ total persistence", "grid units"),
    ("dr_io_ratio", "Inflow/outflow area ratio", ""),
]


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""



# --------------------------------------------------------------------------
# effects against the confluent reference
# --------------------------------------------------------------------------
GRID_LABEL = {
    "sss_lateral_dev": "SSS lateral cosine",
    "straight_lateral_dev": "Straight sinus lateral cosine",
    "ang_transL_transR": "Transverse limb angle L–R",
    "ang_sss_straight": "SSS–straight sinus angle",
    "sss_trans_ang_asym": "SSS–transverse angle asymmetry",
    "degree": "Confluence degree",
    "conf_radius": "Confluence radius",
    "calib_trans_asym": "Transverse calibre asymmetry",
    "trans_vol_asym": "Transverse volume asymmetry",
    "gap_sss_straight": "SSS–straight separation",
    "gap_sss_trans": "SSS–transverse separation",
    "gap_straight_trans": "Straight–transverse separation",
    "graph_endpoints": "Graph endpoints",
    "graph_branchpoints": "Graph branch points",
    "betti1": "First Betti number",
    "tda_H1_n": "$H_1$ generators",
    "tda_H1_sum": "$H_1$ total persistence",
    "tda_H0_mean": "$H_0$ mean persistence",
    "dr_outflow_dominance": "Outflow dominance L/R",
    "dr_io_ratio": "Inflow/outflow area ratio",
    "dr_sss_asym": "SSS drainage asymmetry",
    "dr_mixing_index": "Confluence mixing index",
}
GRID_ORDER = ["SSS_divergent", "SS_divergent", "circular", "trifurcated"]
GRID_HEAD = {"SSS_divergent": "SSS-divergent", "SS_divergent": "SS-divergent",
             "circular": "Circular", "trifurcated": "Trifurcated"}
BAR0, BAR1 = 0.12, 0.88


def effects_grid(effects, posthoc, out_dir, n_total=None):
    """Main-text Figure 3: 22 measures by 4 phenotypes, effect and interval.

    ``effects`` is the frame written by ``scripts/02_describe.py`` as
    ``effects_vs_reference.csv``; ``posthoc`` is ``descriptive_posthoc.csv``,
    used only to mark which comparisons survive Holm correction.
    """
    from torcula.measures import FAMILY

    measures = [m for m in GRID_LABEL if m in set(effects["measure"])]
    if not measures:
        return None
    families = ["geometry", "topology", "drainage"]
    rows = [m for f in families for m in measures if FAMILY.get(m) == f]
    rows += [m for m in measures if m not in rows]

    significant = set()
    if posthoc is not None and len(posthoc):
        for _, r in posthoc.iterrows():
            if r["significant"] and "confluent" in (r["a"], r["b"]):
                other = r["b"] if r["a"] == "confluent" else r["a"]
                significant.add((r["measure"], other))

    sizes = (effects.groupby("phenotype")["n_cmp"].max().to_dict())
    n_ref = int(effects["n_ref"].max())
    if n_total is None:
        n_total = n_ref + int(sum(sizes.values()))

    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    cw, ch, gap = 1.0, 1.0, 0.85
    covx = len(GRID_ORDER) * cw + 0.16

    def bar_x(cell_x, value):
        return cell_x + BAR0 + (np.clip(value, -1, 1) + 1) / 2 * (BAR1 - BAR0)

    fig, ax = plt.subplots(figsize=(5.15, 6.75))
    y, ticks, labels_, last = 0.0, [], [], None
    for m in rows:
        family = FAMILY.get(m, "")
        if family != last:
            y -= 0.42 if last is None else gap
            ax.text(-0.05, y + 0.26, family.capitalize(), fontsize=7.4,
                    style="italic", color="0.30", ha="right", va="center")
            last = family
        defined = 0
        for k, phenotype in enumerate(GRID_ORDER):
            row = effects[(effects["measure"] == m)
                          & (effects["phenotype"] == phenotype)]
            x = k * cw
            if not len(row):
                continue
            defined += int(row["n_cmp"].iloc[0])
            r = float(row["r"].iloc[0])
            if np.isnan(r):
                ax.add_patch(Rectangle((x, y - ch), cw, ch, facecolor="0.95",
                                       edgecolor="white", lw=1.0, hatch="///"))
                ax.text(x + cw / 2, y - ch / 2, f"n = {int(row['n_cmp'].iloc[0])}",
                        ha="center", va="center", fontsize=6.2, color="0.45")
                continue
            lo, hi = float(row["lo"].iloc[0]), float(row["hi"].iloc[0])
            star = (m, phenotype) in significant
            ax.add_patch(Rectangle((x, y - ch), cw, ch, facecolor=cmap(norm(r)),
                                   edgecolor="white", lw=1.0))
            if star:
                ax.add_patch(Rectangle((x + .03, y - ch + .03), cw - .06, ch - .06,
                                       facecolor="none", edgecolor="black", lw=1.2))
            ink = "white" if abs(r) > 0.55 else "black"
            faint = "0.92" if ink == "white" else "0.45"
            ax.text(x + cw / 2, y - 0.36, f"{r:+.2f}", ha="center", va="center",
                    fontsize=7.3, color=ink,
                    fontweight="bold" if star else "normal")
            yb = y - 0.74
            ax.plot([x + BAR0, x + BAR1], [yb, yb], lw=.6, color=faint, zorder=2)
            ax.plot([bar_x(x, 0)] * 2, [yb - .07, yb + .07], lw=.6, color=faint,
                    zorder=2)
            ax.plot([bar_x(x, lo), bar_x(x, hi)], [yb, yb], lw=1.4, color=ink,
                    solid_capstyle="butt", zorder=3)
            ax.plot([bar_x(x, r)], [yb], "o", ms=2.1, color=ink, zorder=4)
        total = defined + int(effects[effects["measure"] == m]["n_ref"].max())
        ax.text(covx + 0.22, y - ch / 2, f"{total}", ha="center", va="center",
                fontsize=6.5, color="0.35" if total == n_total else "black")
        ticks.append(y - ch / 2)
        labels_.append(GRID_LABEL[m])
        y -= ch

    for k, phenotype in enumerate(GRID_ORDER):
        ax.text(k * cw + cw / 2, 0.44, GRID_HEAD[phenotype], ha="center",
                va="bottom", fontsize=7.0)
        ax.text(k * cw + cw / 2, 0.11, f"n = {int(sizes.get(phenotype, 0))}",
                ha="center", va="bottom", fontsize=6.4, color="0.40")
    ax.text(covx + 0.22, 0.44, "cases", ha="center", va="bottom", fontsize=6.6,
            color="0.30")
    ax.text(covx + 0.22, 0.11, "defined", ha="center", va="bottom", fontsize=6.6,
            color="0.30")
    ax.text(2 * cw, 0.96, f"compared with the confluent reference (n = {n_ref})",
            ha="center", va="bottom", fontsize=7.8, color="0.25")

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels_, fontsize=6.9)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(-0.02, covx + 0.50)
    ax.set_ylim(y - 0.25, 1.32)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cax = fig.add_axes([0.47, 0.078, 0.27, 0.010])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      ticks=[-0.8, -0.4, 0, 0.4, 0.8])
    cb.ax.tick_params(labelsize=6.2, length=1.8, pad=1.5)
    cb.outline.set_visible(False)
    fig.text(0.445, 0.0765, "colour: rank-biserial effect $r$", fontsize=6.8,
             color="0.25", ha="right", va="bottom")
    fig.text(0.035, 0.032, "Bar under each value: 95% bootstrap interval on a "
             "common $-1$ to $+1$ scale, tick at zero.", fontsize=6.2, color="0.30")
    fig.text(0.035, 0.013, "Bold with a black outline: survives Holm correction. "
             "Hatched: fewer than three cases with the measure defined.",
             fontsize=6.2, color="0.30")
    fig.subplots_adjust(left=0.325, right=0.982, top=0.955, bottom=0.112)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_effects.{ext}", dpi=400)
    plt.close(fig)
    return out_dir / "fig_effects.pdf"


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
    if "tprs" in npz.files:
        # the mean over the cross-validation folds, which is the estimate the
        # paper quotes; a single pooled out-of-fold curve reads lower
        grid, tprs, aucs = npz["fpr_grid"], npz["tprs"], npz["fold_auc"]
        mean_tpr, sd_tpr = tprs.mean(0), tprs.std(0)
        ax[0].fill_between(grid, np.clip(mean_tpr - sd_tpr, 0, 1),
                           np.clip(mean_tpr + sd_tpr, 0, 1),
                           color="#0072B2", alpha=.18, lw=0,
                           label="$\\pm$1 SD across folds")
        for curve in tprs:
            ax[0].plot(grid, curve, color="#0072B2", lw=.5, alpha=.18)
        ax[0].plot(grid, mean_tpr, color="#0072B2", lw=2.2,
                   label=f"mean of {len(tprs)} folds "
                         f"(AUC {aucs.mean():.3f} $\\pm$ {aucs.std():.3f})")
    else:
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, lw=2, color="#0072B2",
                   label=f"out-of-fold ROC (AUC {roc_auc_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", lw=.9, color="0.6")
    ax[0].set_xlabel("1 $-$ specificity"); ax[0].set_ylabel("sensitivity")
    ax[0].set_title("a  Discrimination", loc="left", fontsize=11, fontweight="bold")
    ax[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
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

    effects_csv = cfg.results / "effects_vs_reference.csv"
    if effects_csv.exists():
        posthoc_csv = cfg.results / "descriptive_posthoc.csv"
        posthoc = pd.read_csv(posthoc_csv) if posthoc_csv.exists() else None
        written = effects_grid(pd.read_csv(effects_csv), posthoc, out_dir,
                               n_total=len(panel))
        print(f"wrote {written}" if written else "no panel measures to plot")
    else:
        print("no effects_vs_reference.csv yet; run scripts/02_describe.py first")

    oof = cfg.results / "binary_oof.npz"
    if oof.exists():
        roc_calibration(np.load(oof), out_dir)
        print(f"wrote {out_dir / 'fig_roc_calibration.pdf'}")
    else:
        print("no binary_oof.npz yet; run scripts/03_classify.py first")


if __name__ == "__main__":
    main()
