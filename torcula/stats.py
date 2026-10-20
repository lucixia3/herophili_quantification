"""Descriptive statistics for the measurement panel.

The analysis is deliberately non-parametric: none of these measures is
symmetric, several are counts, and a few are censored at zero by the way the
graph is built. Kruskal-Wallis across the five phenotypes with
Benjamini-Hochberg control over the whole panel, then Holm-corrected
Mann-Whitney U for the pairwise comparisons inside each measure.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from .labels import PHENOTYPES

ORDER = [1, 3, 2, 4, 5]  # frequent phenotypes first, as in the paper's figures


def epsilon_squared(H: float, n: int, k: int) -> float:
    """Kruskal-Wallis effect size, (H - k + 1) / (n - k)."""
    return float((H - k + 1) / (n - k)) if n > k else np.nan


def rank_biserial(a, b) -> float:
    """r = 2 * AUC - 1 from the Mann-Whitney U. Positive means a ranks higher."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    U = mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * (U / (len(a) * len(b))) - 1)


def panel_statistics(df: pd.DataFrame, measures, label_col: str = "label_gt"):
    """Omnibus and post-hoc statistics for a whole panel.

    Returns ``(omnibus, per_group, posthoc)`` as three data frames. The
    Benjamini-Hochberg correction spans every measure passed in, so the panel
    must be fixed before this is called; selecting measures first and
    correcting afterwards would not give honest q values.
    """
    labels = df[label_col].astype(int).values
    omnibus, per_group, posthoc = [], [], []

    for name in measures:
        values = df[name].values.astype(float)
        groups = [values[labels == c][~np.isnan(values[labels == c])] for c in ORDER]
        if min(len(g) for g in groups) < 2:
            continue
        H, p = kruskal(*groups)
        n_valid = int(np.isfinite(values).sum())
        omnibus.append(dict(measure=name, H=H, p=p,
                            eps2=epsilon_squared(H, n_valid, len(ORDER)),
                            n_valid=n_valid))
        for code in ORDER:
            v = values[labels == code]
            per_group.append(dict(
                measure=name, phenotype=PHENOTYPES[code], code=code,
                n=int(np.isfinite(v).sum()), median=np.nanmedian(v),
                q1=np.nanpercentile(v, 25), q3=np.nanpercentile(v, 75)))

        pairs, raw, effects = [], [], []
        for a, b in combinations(ORDER, 2):
            va, vb = values[labels == a], values[labels == b]
            va, vb = va[~np.isnan(va)], vb[~np.isnan(vb)]
            if len(va) < 3 or len(vb) < 3:
                continue
            pairs.append((a, b))
            raw.append(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
            effects.append(rank_biserial(va, vb))
        if raw:
            adjusted = multipletests(raw, method="holm")[1]
            for (a, b), p_raw, p_adj, r in zip(pairs, raw, adjusted, effects):
                posthoc.append(dict(measure=name, a=PHENOTYPES[a], b=PHENOTYPES[b],
                                    p_raw=p_raw, p_holm=p_adj, r=r,
                                    significant=p_adj < 0.05))

    omnibus = pd.DataFrame(omnibus)
    if len(omnibus):
        omnibus["q_BH"] = multipletests(omnibus["p"].values, method="fdr_bh")[1]
        omnibus = omnibus.sort_values("p").reset_index(drop=True)
    return omnibus, pd.DataFrame(per_group), pd.DataFrame(posthoc)


def effects_against_reference(df: pd.DataFrame, measures, label_col: str = "label_gt",
                              reference: int = 1, n_boot: int = 1000,
                              seed: int = 42):
    """Rank-biserial effect of every measure against one reference phenotype,
    for every other phenotype, with percentile bootstrap intervals.

    This is deliberately unconditional: every measure and every phenotype gets
    an interval whether or not the pairwise test was significant, because
    reporting effect sizes only where a test passed is a selected, and so
    biased, summary. Comparisons with fewer than three cases on either side
    are returned with ``nan`` rather than dropped, so the coverage stays
    visible.

    Returns one row per (measure, phenotype) with ``r``, ``lo``, ``hi`` and the
    two group sizes.
    """
    rng = np.random.default_rng(seed)
    labels = df[label_col].astype(int).values
    others = [c for c in ORDER if c != reference]
    rows = []
    for name in measures:
        values = df[name].values.astype(float)
        ref = values[labels == reference]
        ref = ref[~np.isnan(ref)]
        for code in others:
            cmp_ = values[labels == code]
            cmp_ = cmp_[~np.isnan(cmp_)]
            if len(ref) < 3 or len(cmp_) < 3:
                rows.append(dict(measure=name, phenotype=PHENOTYPES[code],
                                 code=code, n_ref=len(ref), n_cmp=len(cmp_),
                                 r=np.nan, lo=np.nan, hi=np.nan))
                continue
            draws = np.empty(n_boot)
            for i in range(n_boot):
                a = rng.choice(cmp_, len(cmp_), replace=True)
                b = rng.choice(ref, len(ref), replace=True)
                draws[i] = rank_biserial(a, b)
            draws = draws[~np.isnan(draws)]
            lo, hi = (np.percentile(draws, [2.5, 97.5]) if len(draws)
                      else (np.nan, np.nan))
            rows.append(dict(measure=name, phenotype=PHENOTYPES[code],
                             code=code, n_ref=len(ref), n_cmp=len(cmp_),
                             r=rank_biserial(cmp_, ref), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def icc1(df: pd.DataFrame, value_col: str, subject_col: str = "pid") -> float:
    """ICC(1), one-way random effects, for repeated measurements per subject.

    Used for the perturbation experiments: each case is re-processed several
    times under a perturbation and the coefficient says how much of the
    variance is between cases rather than between replicates.
    """
    d = df[[subject_col, value_col]].dropna()
    grouped = d.groupby(subject_col)[value_col]
    counts = grouped.size()
    if len(counts) < 2 or len(d) == len(counts):
        return np.nan
    k = counts.mean()
    grand = d[value_col].mean()
    ms_between = (counts * (grouped.mean() - grand) ** 2).sum() / (len(counts) - 1)
    ms_within = sum(((v - v.mean()) ** 2).sum() for _, v in grouped) / (len(d) - len(counts))
    denominator = ms_between + (k - 1) * ms_within
    return float((ms_between - ms_within) / denominator) if denominator > 0 else np.nan


def koo_li(value: float) -> str:
    """Koo and Li (2016) reliability bands."""
    if np.isnan(value):
        return "undefined"
    if value >= 0.90:
        return "excellent"
    if value >= 0.75:
        return "good"
    if value >= 0.50:
        return "moderate"
    return "poor"
