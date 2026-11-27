"""Metrics, decision rules and significance tests."""
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def metrics(y, pred, score=None):
    out = {"precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0)}
    if score is not None:
        out["roc_auc"] = roc_auc_score(y, score)
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------- decision rules
def best_threshold(y, score):
    """Threshold that maximises F1 (to be chosen on validation data only)."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / (p + r + 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i]), float(f1[i])


def top_k_per_race(race_ids, score, k=3):
    """Predict a podium for the k highest-scored drivers of every race.

    Every race has exactly three podium finishers, so this rule needs no
    threshold and always predicts the correct number of podiums per race.
    """
    s = pd.DataFrame({"race": np.asarray(race_ids), "score": np.asarray(score)})
    rank = s.groupby("race")["score"].rank(method="first", ascending=False)
    return (rank <= k).astype(int).values


def grid_rule(X):
    """Baseline: podium if the driver starts from grid positions 1-3."""
    g = np.asarray(X["grid"])
    return ((g >= 1) & (g <= 3)).astype(int)


def grid_score(X):
    """Baseline score: better (smaller) grid position -> higher score."""
    return -np.asarray(X["grid"], dtype=float)


# ---------------------------------------------------------------- bootstrap
def bootstrap_f1_diff(y, pred_a, pred_b, groups=None, n=1000, seed=42):
    """95% bootstrap interval of F1(a) - F1(b).

    If `groups` (race ids) is given, whole races are resampled (cluster
    bootstrap), because the drivers of one race are not independent.
    """
    rng = np.random.default_rng(seed)
    y, pa, pb = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    if groups is None:
        index_sets = None
    else:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        pos = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n):
        if groups is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        diffs.append(f1_score(y[i], pa[i]) - f1_score(y[i], pb[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_auc_diff(y, score_a, score_b, groups, n=1000, seed=42):
    """95% cluster-bootstrap interval of ROC-AUC(a) - ROC-AUC(b)."""
    rng = np.random.default_rng(seed)
    y, sa, sb, groups = map(np.asarray, (y, score_a, score_b, groups))
    uniq = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n):
        i = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        diffs.append(roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
