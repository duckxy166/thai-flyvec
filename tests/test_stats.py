import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from thai_flyvec.stats import (
    bootstrap_indices,
    f1_observed,
    f1_resampled,
    holm,
    indicator,
    multi_bootstrap,
    spearman_observed,
    spearman_resampled,
)


def test_bootstrap_indices_shape_range_and_seed():
    idx = bootstrap_indices(7, n_boot=50, seed=3)
    assert idx.shape == (50, 7)
    assert idx.min() >= 0 and idx.max() < 7
    assert np.array_equal(idx, bootstrap_indices(7, n_boot=50, seed=3))
    assert not np.array_equal(idx, bootstrap_indices(7, n_boot=50, seed=4))
    with pytest.raises(ValueError):
        bootstrap_indices(0)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 5, size=40).astype(float)  # many ties, like human scores
    pred = rng.integers(0, 4, size=(3, 2, 40)).astype(float)  # like bit overlaps
    observed = spearman_observed(pred, gold)
    assert observed.shape == (3, 2)
    for m in range(3):
        for s in range(2):
            assert observed[m, s] == pytest.approx(spearmanr(pred[m, s], gold).statistic)

    idx = bootstrap_indices(40, n_boot=20, seed=1)
    resampled = spearman_resampled(pred, gold, idx, chunk=7)
    assert resampled.shape == (20, 3, 2)
    for b in (0, 9, 19):
        expected = spearmanr(pred[1, 0][idx[b]], gold[idx[b]]).statistic
        assert resampled[b, 1, 0] == pytest.approx(expected)


def test_spearman_is_nan_for_constant_predictions():
    assert np.isnan(spearman_observed(np.ones(5), np.arange(5.0)))


def test_single_label_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=60)
    pred = rng.integers(0, 4, size=(2, 60))
    y_true, y_pred = indicator(y, 4), indicator(pred, 4)
    observed = f1_observed(y_true, y_pred, skip_empty=True)
    for m in range(2):
        assert observed[m] == pytest.approx(f1_score(y, pred[m], average="macro"))

    idx = bootstrap_indices(60, n_boot=15, seed=2)
    resampled = f1_resampled(y_true, y_pred, idx, skip_empty=True, chunk=4)
    assert resampled.shape == (15, 2)
    for b in (0, 7, 14):
        expected = f1_score(y[idx[b]], pred[1][idx[b]], average="macro")
        assert resampled[b, 1] == pytest.approx(expected)


def test_single_label_f1_skips_a_class_absent_from_truth_and_prediction():
    y, pred = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    value = f1_observed(indicator(y, 3), indicator(pred, 3), skip_empty=True)
    assert value == pytest.approx(f1_score(y, pred, average="macro"))


def test_multi_label_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    y_true = rng.random((50, 5)) < 0.3
    y_true[:, 4] = False  # a label nobody has
    y_pred = rng.random((3, 50, 5)) < 0.3
    y_pred[:, :, 4] = False
    observed = f1_observed(y_true, y_pred)
    idx = bootstrap_indices(50, n_boot=10, seed=0)
    resampled = f1_resampled(y_true, y_pred, idx)
    for m in range(3):
        expected = f1_score(y_true, y_pred[m], average="macro", zero_division=0)
        assert observed[m] == pytest.approx(expected)
        expected = f1_score(y_true[idx[3]], y_pred[m][idx[3]], average="macro", zero_division=0)
        assert resampled[3, m] == pytest.approx(expected)


def test_multi_bootstrap_detects_a_clear_difference_and_not_a_null_one():
    rng = np.random.default_rng(0)
    n_boot, n_seeds = 2000, 3
    good = 0.6 + 0.01 * rng.standard_normal((n_boot, n_seeds))
    bad = 0.4 + 0.01 * rng.standard_normal((n_boot, n_seeds))
    result = multi_bootstrap(good.mean(axis=0), bad.mean(axis=0), good, bad, seed=1)
    assert result["diff"] == pytest.approx(0.2, abs=0.01)
    assert result["ci_low"] > 0.15 and result["ci_high"] < 0.25
    assert result["p"] == pytest.approx(2 / (n_boot + 1))  # smallest value the smoothing allows
    assert result["n_boot"] == n_boot

    same = 0.4 + 0.01 * rng.standard_normal((n_boot, n_seeds))
    result = multi_bootstrap(bad.mean(axis=0), same.mean(axis=0), bad, same, seed=1)
    assert result["ci_low"] < 0 < result["ci_high"]
    assert result["p"] > 0.05


def test_multi_bootstrap_widens_with_seed_variance():
    rng = np.random.default_rng(0)
    items = 0.01 * rng.standard_normal((2000, 1))
    stable = 0.5 + np.repeat(items, 3, axis=1)
    unstable = stable + np.array([-0.1, 0.0, 0.1])  # seeds disagree
    other = 0.5 + 0.01 * rng.standard_normal((2000, 3))
    narrow = multi_bootstrap(stable.mean(axis=0), other.mean(axis=0), stable, other)
    wide = multi_bootstrap(unstable.mean(axis=0), other.mean(axis=0), unstable, other)
    assert wide["ci_high"] - wide["ci_low"] > 3 * (narrow["ci_high"] - narrow["ci_low"])


def test_multi_bootstrap_needs_the_same_draws():
    with pytest.raises(ValueError):
        multi_bootstrap([0.1], [0.2], np.zeros((5, 1)), np.zeros((6, 1)))


def test_holm_adjustment():
    adjusted = holm([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    assert len(holm([])) == 0


def test_multi_bootstrap_without_a_defined_draw():
    result = multi_bootstrap([0.5], [0.4], np.full((4, 1), np.nan), np.zeros((4, 1)))
    assert result["diff"] == pytest.approx(0.1)
    assert np.isnan(result["p"]) and np.isnan(result["ci_low"]) and result["n_boot"] == 0
