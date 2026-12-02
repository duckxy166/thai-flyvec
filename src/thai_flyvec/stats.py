"""Significance of the difference between two models (issue #70, docs/decisions.md D12).

Every model is scored on the same test items (word pairs or texts) with a few
training seeds. The uncertainty of a difference therefore has two sources, the
test items and the seeds, and both are resampled (the multi-bootstrap of
Sellam et al., ICLR 2022):

1. `bootstrap_indices` draws the test items with replacement, once for all
   models, so the comparison is paired on the items (Koehn, EMNLP 2004).
2. `spearman_resampled` / `f1_resampled` score every (model, seed) on every
   draw.
3. `multi_bootstrap` also draws the seeds of each model with replacement and
   returns the difference of the seed means with a percentile confidence
   interval and a two-sided p-value.

`holm` adjusts the p-values of one family of comparisons (Holm, 1979).
"""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def bootstrap_indices(n_items: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """`(n_boot, n_items)` item indices drawn with replacement."""
    if n_items < 1 or n_boot < 1:
        raise ValueError("n_items and n_boot must be positive")
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items), dtype=np.int32)


def _spearman(pred: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Spearman rho along the last axis, with average ranks for ties; NaN if either side is constant."""
    from scipy.stats import rankdata

    a = rankdata(pred, axis=-1)
    b = rankdata(gold, axis=-1)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (a * b).sum(axis=-1) / denom, np.nan)


def spearman_resampled(pred, gold, idx: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Spearman rho of every row of `pred` against `gold` on every draw of `idx`.

    `pred` is `(..., n_items)` (for example models x seeds x items), `gold`
    `(n_items,)` and `idx` `(n_boot, n_items)`. Returns `(n_boot, ...)`.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gold = np.asarray(gold, dtype=np.float64)
    if pred.shape[-1] != len(gold):
        raise ValueError("one prediction per gold score")
    lead = pred.shape[:-1]
    flat = pred.reshape(-1, len(gold))
    out = np.empty((len(idx), len(flat)))
    for start in range(0, len(idx), chunk):
        part = idx[start : start + chunk]
        out[start : start + chunk] = _spearman(flat[:, part].transpose(1, 0, 2), gold[part][:, None, :])
    return out.reshape(len(idx), *lead)


def spearman_observed(pred, gold) -> np.ndarray:
    """Spearman rho of every row of `pred` against `gold` on the items as they are."""
    pred = np.asarray(pred, dtype=np.float64)
    return _spearman(pred, np.asarray(gold, dtype=np.float64))


def indicator(labels, n_classes: int) -> np.ndarray:
    """One-hot `(..., n_classes)` booleans of integer class labels."""
    labels = np.asarray(labels)
    return labels[..., None] == np.arange(n_classes)


def _macro_f1(tp, fp, fn, skip_empty: bool) -> np.ndarray:
    """Macro-F1 over the last axis of per-label counts.

    A label with no true and no predicted item has F1 0 (scikit-learn's
    `zero_division=0`), or is left out of the mean with `skip_empty`
    (scikit-learn's behaviour for single-label targets, where such a class is
    not among the labels at all).
    """
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2 * tp / denom, np.nan if skip_empty else 0.0)
    return np.nanmean(f1, axis=-1) if skip_empty else f1.mean(axis=-1)


def f1_observed(y_true, y_pred, skip_empty: bool = False) -> np.ndarray:
    """Macro-F1 of 0/1 indicator predictions `(..., n_items, n_labels)` against `y_true`."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = (y_pred & y_true).sum(axis=-2)
    fp = (y_pred & ~y_true).sum(axis=-2)
    fn = (~y_pred & y_true).sum(axis=-2)
    return _macro_f1(tp, fp, fn, skip_empty)


def f1_resampled(y_true, y_pred, idx: np.ndarray, skip_empty: bool = False, chunk: int = 256) -> np.ndarray:
    """Macro-F1 of every row of `y_pred` on every draw of `idx`.

    `y_true` is a 0/1 indicator matrix `(n_items, n_labels)` (one-hot for
    single-label data, see `indicator`), `y_pred` `(..., n_items, n_labels)`
    and `idx` `(n_boot, n_items)`. Returns `(n_boot, ...)`.
    """
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    n_items, n_labels = y_true.shape
    if y_pred.shape[-2:] != (n_items, n_labels):
        raise ValueError("y_pred must end in (n_items, n_labels)")
    lead = y_pred.shape[:-2]
    flat = y_pred.reshape(-1, n_items, n_labels)
    # A draw is the same as weighting every item by how often it was drawn.
    tp = (flat & y_true).astype(np.float32)
    fp = (flat & ~y_true).astype(np.float32)
    fn = (~flat & y_true).astype(np.float32)
    out = np.empty((len(idx), len(flat)))
    for start in range(0, len(idx), chunk):
        part = idx[start : start + chunk]
        weights = np.zeros((len(part), n_items), dtype=np.float32)
        np.add.at(weights, (np.arange(len(part))[:, None], part), 1)
        counts = [np.einsum("bn,mnl->bml", weights, c) for c in (tp, fp, fn)]
        out[start : start + chunk] = _macro_f1(*counts, skip_empty)
    return out.reshape(len(idx), *lead)


def multi_bootstrap(observed_a, observed_b, resampled_a, resampled_b, seed: int = 0, alpha: float = 0.05) -> dict:
    """Difference of the seed means of two models (a minus b), resampling items and seeds.

    `observed_*` is the score of every seed on the real test set, `(n_seeds,)`,
    and `resampled_*` the scores on the item draws, `(n_boot, n_seeds)`, with
    the same draws for both models. For every draw the seeds of each model are
    drawn with replacement, independently for the two models because their
    seeds are unrelated runs. Returns the observed means and their difference,
    the `1 - alpha` percentile interval of the difference and the two-sided
    p-value `2 * min(P(d <= 0), P(d >= 0))` with add-one smoothing.
    """
    observed_a, observed_b = np.atleast_1d(observed_a), np.atleast_1d(observed_b)
    resampled_a, resampled_b = np.atleast_2d(resampled_a), np.atleast_2d(resampled_b)
    if len(resampled_a) != len(resampled_b):
        raise ValueError("both models need the same item draws")
    rng = np.random.default_rng(seed)
    n_boot = len(resampled_a)

    def seed_means(resampled):
        n_seeds = resampled.shape[1]
        picks = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        return np.take_along_axis(resampled, picks, axis=1).mean(axis=1)

    diffs = seed_means(resampled_a) - seed_means(resampled_b)
    diffs = diffs[~np.isnan(diffs)]  # a draw where a score is undefined, e.g. constant predictions
    result = {
        "mean_a": float(observed_a.mean()),
        "mean_b": float(observed_b.mean()),
        "diff": float(observed_a.mean() - observed_b.mean()),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p": float("nan"),
        "n_boot": int(len(diffs)),
    }
    if len(diffs):
        low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
        below = (np.sum(diffs <= 0) + 1) / (len(diffs) + 1)
        above = (np.sum(diffs >= 0) + 1) / (len(diffs) + 1)
        result |= {"ci_low": float(low), "ci_high": float(high), "p": float(min(1.0, 2 * min(below, above)))}
    return result


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out
