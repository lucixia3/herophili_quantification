"""Classifiers, cross-validation and the paired comparison used to judge them.

Two classifiers are evaluated on identical folds:

* a single balanced random forest on the eight pre-specified measures, with
  no ensemble, no stacking and no hyperparameter search, because searching on
  the same cross-validation that reports the score biases it upward;
* a four-threshold cascade, whose thresholds are chosen inside each training
  fold only, as the transparent alternative.

Fold-paired comparisons use the Nadeau and Bengio (2003) corrected paired
t-test. The 25 folds resample the same 266 cases, so the training sets
overlap heavily and an uncorrected paired test, Wilcoxon included, is
anti-conservative.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:  # pragma: no cover
    BalancedRandomForestClassifier = None
    ImbPipeline = None

SEED = 42

TARGETS = {
    "5class": {1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
    "3class": {1: 0, 2: 1, 3: 1, 4: 2, 5: 2},
    "binary": {1: 0, 3: 0, 2: 1, 4: 1, 5: 1},
}


# --------------------------------------------------------------------------
# folds and models
# --------------------------------------------------------------------------
def folds(y, n_splits: int = 5, n_repeats: int = 5, seed: int = SEED):
    """The 25 partitions used throughout. Same seed, so runs are comparable."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def forest(seed: int = SEED):
    if BalancedRandomForestClassifier is None:  # pragma: no cover
        raise ImportError("imbalanced-learn is required for the forest")
    return ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", BalancedRandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, max_features=None,
            random_state=seed, n_jobs=-1)),
    ])


def logistic(seed: int = SEED):
    return ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
    ])


def cv_scores(X, y, splits, multiclass: bool, model_fn=forest):
    """Macro-F1 and AUC per fold. AUC is one-vs-rest macro when multiclass."""
    f1s, aucs = [], []
    for train, test in splits:
        model = model_fn()
        model.fit(X[train], y[train])
        proba = model.predict_proba(X[test])
        pred = proba.argmax(1) if multiclass else (proba[:, 1] >= 0.5).astype(int)
        f1s.append(f1_score(y[test], pred, average="macro"))
        if multiclass:
            try:
                aucs.append(roc_auc_score(y[test], proba, multi_class="ovr",
                                          average="macro"))
            except ValueError:
                aucs.append(np.nan)
        else:
            aucs.append(roc_auc_score(y[test], proba[:, 1]))
    return np.array(f1s), np.array(aucs)


def nested_threshold(X, y, seed: int = SEED, model_fn=forest):
    """Out-of-fold predictions with the operating point chosen inside the
    training partition.

    For each outer fold, inner five-fold posteriors on the training data alone
    pick the threshold that maximises macro-F1; that threshold is then applied
    unchanged to the held-out fold. No threshold is ever tuned on the data
    that scores it.
    """
    grid = np.linspace(0.05, 0.75, 71)
    p_out = np.zeros(len(y))
    y_hat = np.zeros(len(y), int)
    taus = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 1)
        p_inner = np.zeros(len(train))
        for i_tr, i_te in inner.split(X[train], y[train]):
            model = model_fn()
            model.fit(X[train][i_tr], y[train][i_tr])
            p_inner[i_te] = model.predict_proba(X[train][i_te])[:, 1]
        scores = [f1_score(y[train], (p_inner >= tau).astype(int), average="macro")
                  for tau in grid]
        tau = float(grid[int(np.argmax(scores))])
        taus.append(tau)
        model = model_fn()
        model.fit(X[train], y[train])
        p = model.predict_proba(X[test])[:, 1]
        p_out[test] = p
        y_hat[test] = (p >= tau).astype(int)
    return p_out, y_hat, np.array(taus)


def recalibrate_intercept(p, y):
    """Intercept-only logistic recalibration of out-of-fold posteriors.

    The balanced forest under-samples the majority class, so its posteriors
    systematically overstate the probability of a variant. The fix is a single
    shift ``a`` added to the logit of every posterior, chosen by maximum
    likelihood. Because it is a monotone transformation the ranking, and so
    the AUC, is untouched; only the level moves, which is what the Brier score
    is complaining about.

    Returns ``(recalibrated_probabilities, a)``.
    """
    from scipy.optimize import minimize_scalar

    eps = 1e-6
    clipped = np.clip(p, eps, 1 - eps)
    logit = np.log(clipped / (1 - clipped))

    def negative_log_likelihood(a):
        z = logit + a
        # log(1 + exp(z)) computed stably
        log1p_exp = np.logaddexp(0.0, z)
        return float(-(y * (z - log1p_exp) + (1 - y) * (-log1p_exp)).sum())

    a_hat = float(minimize_scalar(negative_log_likelihood, bounds=(-5, 5),
                                  method="bounded").x)
    return 1 / (1 + np.exp(-(logit + a_hat))), a_hat


# --------------------------------------------------------------------------
# the auditable cascade
# --------------------------------------------------------------------------
PROXY = {
    "circular": "tda_H1_sum",          # a closed channel raises loop persistence
    "trifurcated": "graph_endpoints",  # an extra branch raises the endpoint count
    "SSS_divergent": "sss_lateral_dev",  # the SSS turns to one side
    "SS_divergent": "gap_sss_straight",  # the two junctions sit apart
}
CASCADE_5WAY = [("circular", 3), ("trifurcated", 4),
                ("SSS_divergent", 1), ("SS_divergent", 2)]
CASCADE_BINARY = ["circular", "trifurcated", "SSS_divergent"]


def _stage_threshold(score, is_class, remaining):
    """Threshold maximising F1 for this class against the rest, restricted to
    the cases that have not already fired at an earlier stage."""
    s = score[remaining]
    if len(s) < 2 or is_class[remaining].sum() == 0:
        return float(np.nanmax(score)) + 1.0  # unreachable, so the stage never fires
    grid = np.unique(np.percentile(s, np.linspace(2, 98, 49)))
    best_t, best_f1 = grid[0], -1.0
    for tau in grid:
        f1 = f1_score(is_class[remaining].astype(int), (s >= tau).astype(int),
                      average="binary", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = tau, f1
    return float(best_t)


def rule_cascade_5way(frame, y5, splits):
    """Five-way cascade. Returns (macro-F1 per fold, predictions, thresholds)."""
    y_hat = np.full(len(y5), -1)
    fold_f1, tau_log = [], []
    for train, test in splits:
        remaining = np.ones(len(train), bool)
        thresholds = {}
        for stage, cls in CASCADE_5WAY:
            v = frame[PROXY[stage]].values[train].astype(float)
            median = np.nanmedian(v)
            v = np.where(np.isnan(v), median, v)
            tau = _stage_threshold(v, y5[train] == cls, remaining)
            thresholds[stage] = (tau, median)
            remaining = remaining & ~(remaining & (v >= tau))
        tau_log.append({k: v[0] for k, v in thresholds.items()})

        remaining = np.ones(len(test), bool)
        pred = np.zeros(len(test), int)  # default: confluent
        for stage, cls in CASCADE_5WAY:
            tau, median = thresholds[stage]
            v = frame[PROXY[stage]].values[test].astype(float)
            v = np.where(np.isnan(v), median, v)
            fires = remaining & (v >= tau)
            pred[fires] = cls
            remaining = remaining & ~fires
        y_hat[test] = pred
        fold_f1.append(f1_score(y5[test], pred, average="macro"))
    return np.array(fold_f1), y_hat, tau_log


def rule_cascade_binary(frame, y_bin, splits):
    """Binary rule: three stages combined by OR.

    A hard rule gives no probability, so the AUC is computed on a supporting
    score: the largest margin, in training-standardised units, of any measure
    above its threshold. The decision itself is the OR of the three rules.
    """
    y_hat = np.full(len(y_bin), -1)
    score_all = np.full(len(y_bin), np.nan)
    fold_f1, fold_auc, tau_log = [], [], []
    for train, test in splits:
        pred_train = np.zeros(len(train), int)
        thresholds, z_stats = {}, {}
        for stage in CASCADE_BINARY:
            col = PROXY[stage]
            v = frame[col].values[train].astype(float)
            median = np.nanmedian(v)
            v = np.where(np.isnan(v), median, v)
            mu, sd = v.mean(), v.std() + 1e-9
            z_stats[stage] = (median, mu, sd)
            grid = np.unique(np.percentile(v, np.linspace(2, 98, 49)))
            best_t, best_f1 = grid[0], -1.0
            for tau in grid:
                candidate = pred_train | (v >= tau).astype(int)
                f1 = f1_score(y_bin[train], candidate, average="macro")
                if f1 > best_f1:
                    best_t, best_f1 = tau, f1
            thresholds[stage] = best_t
            pred_train = pred_train | (v >= best_t).astype(int)
        tau_log.append(dict(thresholds))

        pred = np.zeros(len(test), int)
        margins = []
        for stage in CASCADE_BINARY:
            median, mu, sd = z_stats[stage]
            v = frame[PROXY[stage]].values[test].astype(float)
            v = np.where(np.isnan(v), median, v)
            tau = thresholds[stage]
            pred = pred | (v >= tau).astype(int)
            margins.append((v - mu) / sd - (tau - mu) / sd)
        score = np.max(np.vstack(margins), axis=0)
        y_hat[test], score_all[test] = pred, score
        fold_f1.append(f1_score(y_bin[test], pred, average="macro"))
        fold_auc.append(roc_auc_score(y_bin[test], score)
                        if len(np.unique(y_bin[test])) >= 2 else np.nan)
    return np.array(fold_f1), np.array(fold_auc), y_hat, score_all, tau_log


# --------------------------------------------------------------------------
# paired comparison
# --------------------------------------------------------------------------
def fold_sizes(splits):
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    return n_train, n_test


def nadeau_bengio(diff, n_train: float, n_test: float) -> dict:
    """Corrected paired t-test for repeated cross-validation.

    The variance is inflated by ``1/k + n_test/n_train`` to account for the
    overlap between training sets, which an ordinary paired test ignores.
    """
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    k = len(diff)
    if k < 2:
        return dict(mean=np.nan, t=np.nan, p_value=np.nan)
    mean = diff.mean()
    variance = diff.var(ddof=1)
    se = np.sqrt(variance * (1 / k + n_test / n_train))
    if se == 0:
        return dict(mean=mean, t=np.nan, p_value=1.0)
    t_stat = mean / se
    p = 2 * (1 - student_t.cdf(abs(t_stat), k - 1))
    return dict(mean=float(mean), t=float(t_stat), p_value=float(p))
