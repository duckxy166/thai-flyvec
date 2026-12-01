"""Is FlyVec significantly better or worse than each baseline? (issue #70, docs/decisions.md D12)

    python scripts/run_significance.py --models-dir models/lr0.3      # w = 11, seeds 0 1 2
    python scripts/run_significance.py --summarize-only               # from the saved predictions

Reuses the models of `scripts/run_experiments.py` and `scripts/run_glove.py`
(no training). For FlyVec and binarized word2vec at k = 8 16 32, word2vec,
GloVe and fastText it first saves what every model predicts for every test item,

- the cosine of every word pair of TH-SimLex-999 / TH-WordSim-353 that all
  models know,
- the wisesight_sentiment test label,
- the prachathai-67k test topics (skipped with `--skip-topic`),

in `results/significance/predictions.npz`, one seed at a time (a seed that is
already in `results/runs/significance/` is not computed again). It then
compares FlyVec with word2vec binary at the same k, word2vec, GloVe and
fastText by resampling the test items and the seeds (`thai_flyvec.stats`) and
writes `results/significance/comparisons.csv` and `summary.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import run_analysis  # noqa: E402

from thai_flyvec import stats, use_utf8_output  # noqa: E402
from thai_flyvec.evaluate import (  # noqa: E402
    PRACHATHAI_TOPICS,
    cosine,
    known_pairs,
    load_prachathai,
    load_similarity_pairs,
    load_wisesight,
    sentiment,
    topic_classification,
)
from thai_flyvec.preprocess import Corpus  # noqa: E402
from thai_flyvec.report import to_markdown  # noqa: E402

K_VALUES = (8, 16, 32)
N_SENTIMENT_CLASSES = 4
TASKS = {
    "th-simlex-999": ("Spearman ρ", "TH-SimLex-999"),
    "th-wordsim-353": ("Spearman ρ", "TH-WordSim-353"),
    "wisesight": ("macro-F1", "wisesight_sentiment"),
    "prachathai": ("macro-F1", "prachathai-67k"),
}
DENSE = ("word2vec", "glove", "fasttext")


def model_key(model: str, k) -> str:
    return f"{model}_k{int(k)}" if k is not None else model


def label(key: str) -> str:
    model, _, k = key.partition("_k")
    name = run_analysis.ANALYSIS_MODEL_LABELS.get(model, model)
    return f"{name} k = {k}" if k else name


# --- predictions -------------------------------------------------------------------


def collect_seed(corpus, models_dir, w, seed, similarity, wisesight, prachathai, n_jobs) -> dict:
    """What every model predicts for every test item, as arrays keyed `<task>/<model>`."""
    embeds = [
        (model_key(model, k), embed)
        for model, k, embed in run_analysis.embeddings(corpus, models_dir, w, seed, K_VALUES)
        if model != "fasttext_subword"  # same vectors as fastText on the pairs all models know
    ]
    out = {}
    for task, pairs in similarity.items():
        common = known_pairs(pairs, *(embed for _, embed in embeds))
        out[f"{task}/gold"] = np.array([score for _, _, score in common])
        for key, embed in embeds:
            out[f"{task}/{key}"] = np.array([cosine(embed.get(w1), embed.get(w2)) for w1, w2, _ in common])
    out["wisesight/gold"] = np.asarray(wisesight["test"][1], dtype=np.int8)
    for key, embed in embeds:
        result = sentiment(embed, wisesight, seed=seed, return_predictions=True)
        out[f"wisesight/{key}"] = result["test_pred"].astype(np.int8)
        print(f"    wisesight {key}: macro-F1 {result['macro_f1']:.3f}", flush=True)
    if prachathai is not None:
        out["prachathai/gold"] = np.asarray(prachathai["test"][1], dtype=bool)
        for key, embed in embeds:
            result = topic_classification(embed, prachathai, seed=seed, n_jobs=n_jobs, return_predictions=True)
            out[f"prachathai/{key}"] = result["test_pred"].astype(bool)
            print(f"    prachathai {key}: macro-F1 {result['macro_f1']:.3f}", flush=True)
    return out


def merge_seeds(per_seed: dict[int, dict]) -> dict:
    """Stack the seeds: `<task>/gold` stays `(items, ...)`, `<task>/<model>` becomes `(seeds, items, ...)`."""
    seeds = sorted(per_seed)
    merged = {"seeds": np.array(seeds)}
    for name in per_seed[seeds[0]]:
        if not all(name in per_seed[s] for s in seeds):
            continue  # a task some seed was run without
        arrays = [np.asarray(per_seed[s][name]) for s in seeds]
        if name.endswith("/gold"):
            if any(not np.array_equal(arrays[0], a) for a in arrays[1:]):
                raise ValueError(f"{name} differs between seeds")
            merged[name] = arrays[0]
        else:
            merged[name] = np.stack(arrays)
    return merged


# --- comparisons -------------------------------------------------------------------


def comparison_pairs(keys) -> list[tuple[str, str]]:
    """FlyVec at every k against binarized word2vec at the same k and every dense model."""
    pairs = []
    for k in K_VALUES:
        fly = model_key("flyvec", k)
        if fly not in keys:
            continue
        pairs += [(fly, b) for b in (model_key("word2vec_binary", k), *DENSE) if b in keys]
    return pairs


def compare_task(data: dict, task: str, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """One row per comparison of `task`, with Holm-adjusted p-values over the task's comparisons."""
    keys = sorted(name.split("/", 1)[1] for name in data if name.startswith(f"{task}/") and not name.endswith("/gold"))
    gold = data[f"{task}/gold"]
    pred = np.stack([data[f"{task}/{key}"] for key in keys])  # (models, seeds, items, ...)
    idx = stats.bootstrap_indices(len(gold), n_boot, seed)
    if TASKS[task][0] == "Spearman ρ":
        observed = stats.spearman_observed(pred, gold)
        resampled = stats.spearman_resampled(pred, gold, idx)
    else:
        single_label = gold.ndim == 1
        y_true = stats.indicator(gold, N_SENTIMENT_CLASSES) if single_label else gold
        y_pred = stats.indicator(pred, N_SENTIMENT_CLASSES) if single_label else pred
        observed = stats.f1_observed(y_true, y_pred, skip_empty=single_label)
        resampled = stats.f1_resampled(y_true, y_pred, idx, skip_empty=single_label)
    at = {key: i for i, key in enumerate(keys)}
    rows = []
    for n, (a, b) in enumerate(comparison_pairs(keys)):
        result = stats.multi_bootstrap(
            observed[at[a]], observed[at[b]], resampled[:, at[a]], resampled[:, at[b]], seed=seed + 1 + n
        )
        rows.append({"task": task, "metric": TASKS[task][0], "n_items": len(gold),
                     "n_seeds": pred.shape[1], "model_a": a, "model_b": b} | result)  # fmt: skip
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = stats.holm(table["p"])
        table["verdict"] = [verdict(d, p) for d, p in zip(table["diff"], table["p_holm"])]
    return table


def verdict(diff: float, p_holm: float, alpha: float = 0.05) -> str:
    if not p_holm < alpha:  # also when the p-value is undefined
        return "no significant difference"
    return "FlyVec better" if diff > 0 else "FlyVec worse"


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def write_summary(table: pd.DataFrame, out_dir: Path, n_boot: int) -> None:
    parts = [
        "# Significance of FlyVec against each baseline (issue #70)",
        "",
        f"w = 11. Difference of the seed means (FlyVec minus baseline) with a 95% interval from {n_boot:,} "
        "multi-bootstrap draws of the test items and the seeds, a two-sided p-value, and the p-value after "
        "Holm's adjustment over the comparisons of the same test set. Written by `scripts/run_significance.py`.",
        "",
    ]
    for task, (metric, title) in TASKS.items():
        d = table[table["task"] == task]
        if d.empty:
            continue
        shown = pd.DataFrame(
            {
                "FlyVec": [label(a) for a in d["model_a"]],
                "baseline": [label(b) for b in d["model_b"]],
                f"FlyVec {metric}": [f"{v:.3f}" for v in d["mean_a"]],
                f"baseline {metric}": [f"{v:.3f}" for v in d["mean_b"]],
                "difference": [f"{v:+.3f}" for v in d["diff"]],
                "95% interval": [f"[{lo:+.3f}, {hi:+.3f}]" for lo, hi in zip(d["ci_low"], d["ci_high"])],
                "p": [_p(v) for v in d["p"]],
                "p (Holm)": [_p(v) for v in d["p_holm"]],
                "verdict": d["verdict"],
            }
        )
        n_items, n_seeds = int(d["n_items"].iloc[0]), int(d["n_seeds"].iloc[0])
        parts += [f"## {title}: {metric}", "", f"{n_items:,} test items, {n_seeds} seeds per model", "",
                  to_markdown(shown), ""]  # fmt: skip
    counts = table.groupby(["task", "verdict"]).size().unstack(fill_value=0)
    counts = counts.reindex([t for t in TASKS if t in counts.index]).reset_index()
    parts += ["## Number of comparisons by verdict", "", to_markdown(counts), ""]
    (out_dir / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.md'}")


def main() -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "lr0.3")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--w", type=int, default=11)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--workers", type=int, default=4, help="processes for tokenizing and the topic classifier")
    parser.add_argument("--skip-topic", action="store_true", help="leave out prachathai-67k")
    parser.add_argument("--collect-only", action="store_true", help="save one seed's predictions and stop")
    parser.add_argument("--summarize-only", action="store_true", help="only resample the saved predictions")
    args = parser.parse_args()

    out_dir = args.results_dir / "significance"
    cache_dir = args.results_dir / "runs" / "significance"
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = out_dir / "predictions.npz"

    if not args.summarize_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        missing = [s for s in args.seeds if not (cache_dir / f"w{args.w}_s{s}.npz").exists()]
        if missing:
            corpus = Corpus.load(args.data_dir / "processed")
            similarity = {
                task: load_similarity_pairs(args.data_dir / "eval" / name)
                for task, name in run_analysis.SIMILARITY_SETS.items()
            }
            wisesight = load_wisesight(
                args.data_dir / "raw" / "wisesight", cache=args.data_dir / "processed" / "wisesight_tokens.json"
            )
            prachathai = None
            if not args.skip_topic:
                prachathai = load_prachathai(
                    args.data_dir / "raw" / "prachathai",
                    cache=args.data_dir / "processed" / "prachathai_tokens.json",
                    workers=args.workers,
                )
            for seed in missing:
                print(f"w={args.w} seed={seed}", flush=True)
                arrays = collect_seed(
                    corpus, args.models_dir, args.w, seed, similarity, wisesight, prachathai, args.workers
                )
                np.savez_compressed(cache_dir / f"w{args.w}_s{seed}.npz", **arrays)
        if args.collect_only:
            return
        per_seed = {s: dict(np.load(cache_dir / f"w{args.w}_s{s}.npz")) for s in args.seeds}
        np.savez_compressed(predictions, **merge_seeds(per_seed))
        print(f"wrote {predictions}")

    data = dict(np.load(predictions))
    tables = [compare_task(data, task, args.n_boot) for task in TASKS if f"{task}/gold" in data]
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out_dir / "comparisons.csv", index=False)
    print(f"wrote {out_dir / 'comparisons.csv'}")
    write_summary(table, out_dir, args.n_boot)


if __name__ == "__main__":
    main()
