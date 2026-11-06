import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "libero"))
from metrics import auroc, bootstrap_auroc, roc_curve, threshold_at_fpr, zscore_within  # noqa: E402


def test_perfect_and_inverted():
    y = [0, 0, 1, 1]
    assert auroc([0.1, 0.2, 0.8, 0.9], y) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], y) == 0.0


def test_ties_count_half():
    assert auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    # fail scores {2, 3}, success {1, 2}: pairs (2>1),(2=2),(3>1),(3>2) -> 3.5/4
    assert auroc([1, 2, 2, 3], [0, 0, 1, 1]) == 3.5 / 4


def test_hand_computed():
    # success: 1, 3 ; fail: 2, 4 -> pairs: 2>1, 2<3, 4>1, 4>3 -> 3/4
    assert auroc([1, 2, 3, 4], [0, 1, 0, 1]) == 0.75


def test_random_near_half():
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=4000), rng.integers(0, 2, 4000)
    assert abs(auroc(s, y) - 0.5) < 0.03


def test_single_class_nan():
    assert np.isnan(auroc([1, 2], [1, 1]))


def test_roc_matches_auroc():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = rng.normal(size=200) + y
    fpr, tpr = roc_curve(s, y)
    assert abs(np.trapezoid(tpr, fpr) - auroc(s, y)) < 1e-9


def test_bootstrap_shapes_and_diff():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 100)
    good, bad = y + 0.3 * rng.normal(size=100), rng.normal(size=100)
    out = bootstrap_auroc({"good": good, "bad": bad}, y, n_boot=200, strata=rng.integers(0, 5, 100))
    assert out["good"]["ci"][0] <= out["good"]["auroc"] <= out["good"]["ci"][1]
    assert out["good - bad"]["ci"][0] > 0


def test_threshold_and_zscore():
    thr = threshold_at_fpr(np.arange(100), 0.1)
    assert (np.arange(100) > thr).mean() <= 0.1
    z = zscore_within([1, 2, 3, 10, 20, 30], [0, 0, 0, 1, 1, 1])
    assert np.allclose(z[:3], z[3:])
