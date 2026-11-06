"""Detection metrics. numpy only. Convention: label 1 = failure, higher score = more suspicious."""

from __future__ import annotations

import numpy as np


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties share the mean rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(scores, labels) -> float:
    """P(score_fail > score_success) + 0.5 P(tie), via the Mann-Whitney U statistic."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    ok = np.isfinite(s)  # missing scores (NaN) are dropped
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """(fpr, tpr) over all thresholds, from (0, 0) to (1, 1)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    thr = np.unique(s)[::-1]
    fpr = [0.0] + [float((s[~y] >= t).mean()) for t in thr]
    tpr = [0.0] + [float((s[y] >= t).mean()) for t in thr]
    return np.array(fpr), np.array(tpr)


def bootstrap_auroc(score_sets: dict[str, np.ndarray], labels, n_boot: int = 1000, seed: int = 0,
                    strata=None) -> dict:
    """AUROC + 95% CI for each signal and for every pairwise difference, with paired
    resampling of episodes (stratified by ``strata``, e.g. task id, if given)."""
    y = np.asarray(labels).astype(bool)
    n = len(y)
    rng = np.random.default_rng(seed)
    groups = [np.arange(n)] if strata is None else [np.flatnonzero(np.asarray(strata) == g) for g in np.unique(strata)]
    names = list(score_sets)
    boots = {k: [] for k in names}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        for k in names:
            boots[k].append(auroc(np.asarray(score_sets[k])[idx], y[idx]))
    out = {}
    for k in names:
        b = np.array(boots[k])
        out[k] = {"auroc": auroc(score_sets[k], y), "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]}
    for i, a in enumerate(names):
        for c in names[i + 1 :]:
            d = np.array(boots[a]) - np.array(boots[c])
            out[f"{a} - {c}"] = {
                "diff": out[a]["auroc"] - out[c]["auroc"],
                "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                "p_le_0": float(np.nanmean(d <= 0)),
            }
    return out


def threshold_at_fpr(success_scores, fpr: float) -> float:
    """Threshold that flags at most ``fpr`` of successful episodes (flag = score > thr)."""
    return float(np.quantile(np.asarray(success_scores, dtype=float), 1 - fpr, method="higher"))


def zscore_within(values, groups) -> np.ndarray:
    """z-score values within each group (label-free: uses all members of the group)."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    out = np.empty_like(v)
    for k in np.unique(g):
        m = g == k
        sd = v[m].std()
        out[m] = (v[m] - v[m].mean()) / (sd if sd > 0 else 1.0)
    return out
