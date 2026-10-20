#!/usr/bin/env python3
"""Step 4: classification, on all three target formulations.

Evaluates the balanced random forest on the eight pre-specified measures
against the five-phenotype target, the three-group mechanism recoding and the
binary variant-against-common target, all on identical folds. Then the
auditable four-threshold cascade on the same folds, the nested operating
point, calibration, and the leave-one-measure-out contribution.

    python scripts/03_classify.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, classification_report,
                             confusion_matrix, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torcula.config import Config                                    # noqa: E402
from torcula.measures import DETECTOR_MEASURES, FAMILY               # noqa: E402
from torcula.models import (TARGETS, cv_scores, fold_sizes, folds,    # noqa: E402
                            logistic, nadeau_bengio, nested_threshold,
                            recalibrate_intercept, rule_cascade_5way,
                            rule_cascade_binary)

warnings.filterwarnings("ignore")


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
    labels = df["label_gt"].astype(int).values

    missing = [m for m in DETECTOR_MEASURES if m not in df.columns]
    if missing:
        raise SystemExit(f"the panel is missing detector measures: {missing}")
    X = df[DETECTOR_MEASURES].values.astype(float)
    coverage = df[DETECTOR_MEASURES].notna().all(axis=1).mean()
    print(f"n = {len(df)}  all eight measures present in {coverage:.1%} of cases\n")

    summary = []
    cached = {}
    for name, mapping in TARGETS.items():
        y = np.array([mapping[c] for c in labels])
        splits = folds(y, seed=cfg.seed)
        f1, auc = cv_scores(X, y, splits, multiclass=(name != "binary"))
        cached[name] = (y, splits, f1, auc)
        summary.append(dict(target=name, model="balanced random forest",
                            macro_f1=f1.mean(), macro_f1_sd=f1.std(),
                            auc=np.nanmean(auc), auc_sd=np.nanstd(auc)))
        print(f"{name:8s} forest   macro-F1 {f1.mean():.3f} +/- {f1.std():.3f}   "
              f"AUC {np.nanmean(auc):.3f} +/- {np.nanstd(auc):.3f}")

    y_bin, splits_bin, f1_forest, auc_forest = cached["binary"]
    baseline = np.zeros_like(y_bin)
    from sklearn.metrics import f1_score
    print(f"\nmajority-class baseline: macro-F1 "
          f"{f1_score(y_bin, baseline, average='macro'):.3f}, "
          f"accuracy {(y_bin == 0).mean():.3f}")

    # ---- the auditable cascade, same folds -------------------------------
    y5 = np.array([TARGETS["5class"][c] for c in labels])
    f1_rule5, _, _ = rule_cascade_5way(df, y5, folds(y5, seed=cfg.seed))
    f1_ruleb, auc_ruleb, yhat_rule, _, _ = rule_cascade_binary(df, y_bin, splits_bin)
    print(f"\nbinary   cascade  macro-F1 {f1_ruleb.mean():.3f} +/- {f1_ruleb.std():.3f}   "
          f"AUC {np.nanmean(auc_ruleb):.3f} +/- {np.nanstd(auc_ruleb):.3f}")
    print(f"5class   cascade  macro-F1 {f1_rule5.mean():.3f} +/- {f1_rule5.std():.3f}")
    summary.append(dict(target="binary", model="threshold cascade",
                        macro_f1=f1_ruleb.mean(), macro_f1_sd=f1_ruleb.std(),
                        auc=np.nanmean(auc_ruleb), auc_sd=np.nanstd(auc_ruleb)))
    summary.append(dict(target="5class", model="threshold cascade",
                        macro_f1=f1_rule5.mean(), macro_f1_sd=f1_rule5.std(),
                        auc=np.nan, auc_sd=np.nan))

    n_train, n_test = fold_sizes(splits_bin)
    for label, a, b in (("AUC, cascade vs forest", auc_ruleb, auc_forest),
                        ("macro-F1, cascade vs forest", f1_ruleb, f1_forest)):
        r = nadeau_bengio(a - b, n_train, n_test)
        print(f"  {label}: delta {r['mean']:+.3f}, Nadeau-Bengio p = {r['p_value']:.3f}")

    # ---- nested operating point and calibration --------------------------
    p_oof, y_hat, taus = nested_threshold(X, y_bin, seed=cfg.seed)
    p_rec, a_hat = recalibrate_intercept(p_oof, y_bin)
    prevalence = y_bin.mean()
    print("\nout-of-fold performance at the nested operating point "
          f"(median threshold {np.median(taus):.2f}):")
    print(classification_report(y_bin, y_hat, target_names=["common", "variant"],
                                digits=3))
    print(f"Brier: raw {brier_score_loss(y_bin, p_oof):.3f}, "
          f"recalibrated {brier_score_loss(y_bin, p_rec):.3f} "
          f"(no-skill reference {prevalence * (1 - prevalence):.3f}), "
          f"intercept shift {a_hat:+.3f}")

    # per-fold ROC curves, so the figure can show the estimate the text quotes
    # rather than one partition's pooled curve
    from torcula.models import forest
    fpr_grid = np.linspace(0, 1, 201)
    tprs = []
    for train, test in splits_bin:
        model = forest(seed=cfg.seed)
        model.fit(X[train], y_bin[train])
        fpr, tpr, _ = roc_curve(y_bin[test], model.predict_proba(X[test])[:, 1])
        interpolated = np.interp(fpr_grid, fpr, tpr)
        interpolated[0] = 0.0
        tprs.append(interpolated)

    np.savez(cfg.results / "binary_oof.npz", p=p_oof, p_recalibrated=p_rec,
             y=y_bin, y_hat=y_hat, taus=taus, a_hat=a_hat,
             confusion=confusion_matrix(y_bin, y_hat),
             fpr_grid=fpr_grid, tprs=np.array(tprs), fold_auc=auc_forest)

    # ---- leave-one-measure-out contribution ------------------------------
    rows = []
    for i, measure in enumerate(DETECTOR_MEASURES):
        keep = [j for j in range(len(DETECTOR_MEASURES)) if j != i]
        _, auc_without = cv_scores(X[:, keep], y_bin, splits_bin, multiclass=False)
        delta = auc_without - auc_forest
        r = nadeau_bengio(-delta, n_train, n_test)
        rows.append(dict(measure=measure, family=FAMILY.get(measure, ""),
                         auc_without=auc_without.mean(),
                         auc_without_sd=auc_without.std(),
                         delta_auc=delta.mean(), delta_sd=delta.std(),
                         nb_p=r["p_value"]))
    contribution = pd.DataFrame(rows).sort_values("delta_auc")
    contribution.to_csv(cfg.results / "contribution.csv", index=False)
    print("\nleave-one-measure-out (negative delta means the measure contributes):")
    print(contribution.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- penalised logistic, as the transparent parametric alternative ---
    _, auc_logit = cv_scores(X, y_bin, splits_bin, multiclass=False, model_fn=logistic)
    print(f"\nL2 logistic AUC {auc_logit.mean():.3f} +/- {auc_logit.std():.3f}")
    summary.append(dict(target="binary", model="L2 logistic",
                        macro_f1=np.nan, macro_f1_sd=np.nan,
                        auc=auc_logit.mean(), auc_sd=auc_logit.std()))

    pd.DataFrame(summary).to_csv(cfg.results / "classification_summary.csv", index=False)
    print(f"\nwrote {cfg.results / 'classification_summary.csv'}")


if __name__ == "__main__":
    main()
