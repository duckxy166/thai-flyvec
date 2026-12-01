"""Training time and speed at use time of every model on one machine (issue #71, docs/decisions.md D13).

    python scripts/run_timing.py --train               # train every model on one thread, then measure
    python scripts/run_timing.py --train --reuse       # a run that stopped: train only what is missing
    python scripts/run_timing.py --models-dir models/lr0.3    # measure saved models only

`--train` trains FlyVec, word2vec, fastText and GloVe again for every seed
with a single thread each (the BLAS pool, gensim's workers and GloVe's OpenMP
threads are all set to 1), in `models/timing/`, and writes
`results/timing/train.csv`. The times of `results/resources.csv` are not
comparable between models: FlyVec ran on one core, gensim on four threads, and
GloVe on another machine.

The use-time part loads the models of one seed and times, on one thread,

- `pair`: the similarity of 1,000,000 random word pairs
- `neighbours`: the 10 nearest words of a query word among all 20,000 words
- `classify`: wisesight test texts from tokens to predicted label (mean word
  vector + logistic regression, the classifier is trained before the clock starts)

for the FlyVec code and the binarized word2vec code packed to bits (popcount
of AND) and for the 300-dim float32 vectors of word2vec, GloVe and fastText
(dot product of unit vectors). Writes `results/timing/inference.csv`,
`summary.md` and `machine.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thai_flyvec import pipeline, timing, use_utf8_output  # noqa: E402
from thai_flyvec.evaluate import load_wisesight, machine_spec, sentence_vectors  # noqa: E402
from thai_flyvec.preprocess import Corpus  # noqa: E402
from thai_flyvec.report import to_markdown  # noqa: E402

TRAIN_KINDS = ("flyvec", "word2vec", "fasttext", "glove")
LABELS = {
    "flyvec": "FlyVec",
    "word2vec_binary": "word2vec binary",
    "word2vec": "word2vec",
    "glove": "GloVe",
    "fasttext": "fastText",
}
OPERATIONS = {
    "pair": ("similarity of one word pair", "ns"),
    "neighbours": ("10 nearest words of one query", "µs"),
    "classify": ("classify one text", "µs"),
}


def single_thread():
    """Limit BLAS and OpenMP pools to one thread for the duration of a `with` block."""
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=1)


# --- training ----------------------------------------------------------------------


def train_all(corpus, models_dir: Path, w: int, seeds, epochs: int, glove_epochs: int, reuse: bool, out: Path) -> None:
    """Train (or with `reuse` read the saved time of) every model; `out` is written after every model."""
    rows = []
    for seed in seeds:
        for kind in TRAIN_KINDS:
            path = pipeline.model_path(models_dir, kind, w, seed)
            if reuse and path.exists() and path.with_suffix(".json").exists():
                print(f"reuse {path.name}", flush=True)
                meta = pipeline.load_meta(path)
            else:
                print(f"train {kind} w={w} seed={seed}", flush=True)
                with single_thread():
                    if kind == "flyvec":
                        meta = pipeline.train_flyvec(corpus, models_dir, w=w, seed=seed, epochs=epochs)
                    elif kind == "glove":
                        meta = pipeline.train_glove(corpus, models_dir, w=w, seed=seed, epochs=glove_epochs, workers=1)
                    else:
                        meta = pipeline.train_baseline(kind, corpus, models_dir, w=w, seed=seed, epochs=epochs, workers=1)
            rows.append({"model": kind, "w": w, "seed": seed, "epochs": meta["epochs"], "threads": 1,
                         "train_minutes": meta["train_minutes"], "size_mb": meta["size_mb"],
                         "codes_mb": meta.get("codes_mb")})  # fmt: skip
            print(f"  {meta['train_minutes']:.2f} min", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


# --- use time ----------------------------------------------------------------------


def representations(corpus, models_dir: Path, w: int, seed: int, k: int):
    """(model, kind, Embedding, array used for similarity) for every model that is saved."""
    words = corpus.words
    flyvec = pipeline.flyvec_embedding(pipeline.load_flyvec(models_dir, w, seed), words, k)
    yield "flyvec", "binary", flyvec, timing.pack_codes(flyvec.matrix)
    w2v = pipeline.load_keyed_vectors(models_dir, "word2vec", w, seed)
    binary = pipeline.binary_embedding(w2v, words, k)
    yield "word2vec_binary", "binary", binary, timing.pack_codes(binary.matrix)
    dense = pipeline.keyed_embedding(w2v, words, "word2vec")
    yield "word2vec", "dense", dense, timing.unit_rows(dense.matrix)
    if pipeline.model_path(models_dir, "glove", w, seed).exists():
        glove = pipeline.glove_embedding(pipeline.load_glove(models_dir, w, seed), words)
        yield "glove", "dense", glove, timing.unit_rows(glove.matrix)
    ft = pipeline.keyed_embedding(pipeline.load_keyed_vectors(models_dir, "fasttext", w, seed), words, "fasttext")
    yield "fasttext", "dense", ft, timing.unit_rows(ft.matrix)


def measure(corpus, models_dir, w, seed, k, wisesight, n_pairs, n_queries, repeats) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    n_words = len(corpus.words)
    left = rng.integers(0, n_words, n_pairs)
    right = rng.integers(0, n_words, n_pairs)
    queries = rng.integers(0, n_words, n_queries)
    train_tokens, train_labels = wisesight["train"]
    test_tokens, _ = wisesight["test"]

    rows = []
    for model, kind, embed, table in representations(corpus, models_dir, w, seed, k):
        if kind == "binary":
            pair = lambda: timing.pair_similarity_binary(table, left, right)  # noqa: E731
            neighbours = lambda: [timing.neighbours_binary(table, q) for q in queries]  # noqa: E731
        else:
            pair = lambda: timing.pair_similarity_dense(table, left, right)  # noqa: E731
            neighbours = lambda: [timing.neighbours_dense(table, q) for q in queries]  # noqa: E731
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0))
        clf.fit(sentence_vectors(embed, train_tokens)[0], np.asarray(train_labels))
        classify = lambda: clf.predict(sentence_vectors(embed, test_tokens)[0])  # noqa: E731

        base = {"model": model, "kind": kind, "width": embed.dim, "table_mb": table.nbytes / 2**20}
        for operation, fn, n in (("pair", pair, n_pairs), ("neighbours", neighbours, n_queries),
                                 ("classify", classify, len(test_tokens))):  # fmt: skip
            seconds = timing.time_call(fn, repeats)
            rows.append(base | {"operation": operation, "n_calls": n, "repeats": repeats}
                        | {f"{name}_seconds_per_call": seconds[name] / n for name in ("median", "min", "max")})  # fmt: skip
            print(f"  {model} {operation}: {seconds['median'] / n * 1e6:.3f} µs", flush=True)
    return pd.DataFrame(rows)


# --- summary -----------------------------------------------------------------------


def write_summary(out_dir: Path) -> None:
    parts = ["# Training time and speed at use time (issue #71)", "",
             "One CPU thread for every model. Written by `scripts/run_timing.py`.", ""]  # fmt: skip
    path = out_dir / "train.csv"
    if path.exists():
        train = pd.read_csv(path)
        g = train.groupby("model", sort=False).agg(
            seeds=("seed", "count"), epochs=("epochs", "first"), mean=("train_minutes", "mean"),
            std=("train_minutes", "std"), size_mb=("size_mb", "mean")
        ).reindex([m for m in TRAIN_KINDS if m in set(train["model"])]).reset_index()  # fmt: skip
        fly = float(g.loc[g["model"] == "flyvec", "mean"].iloc[0]) if "flyvec" in set(g["model"]) else float("nan")
        table = pd.DataFrame(
            {
                "model": [LABELS[m] for m in g["model"]],
                "epochs": g["epochs"],
                "train minutes": [f"{m:.2f} ± {s:.2f}" if pd.notna(s) else f"{m:.2f}" for m, s in zip(g["mean"], g["std"])],
                "times FlyVec": [f"{m / fly:.2f}" for m in g["mean"]],
                "model file MB": [f"{v:.1f}" for v in g["size_mb"]],
            }
        )
        parts += [f"## Training, w = {int(train['w'].iloc[0])}, mean ± std over {int(g['seeds'].max())} seeds", "",
                  to_markdown(table), ""]  # fmt: skip
    path = out_dir / "inference.csv"
    if path.exists():
        df = pd.read_csv(path)
        scale = {"ns": 1e9, "µs": 1e6}
        table = df.drop_duplicates("model")[["model", "kind", "width", "table_mb"]].reset_index(drop=True)
        shown = pd.DataFrame(
            {
                "model": [LABELS[m] for m in table["model"]],
                "stored as": [f"{w} bits" if kind == "binary" else f"{w} float32" for kind, w in zip(table["kind"], table["width"])],
                "table MB": [f"{v:.2f}" for v in table["table_mb"]],
            }
        )
        for operation, (title, unit) in OPERATIONS.items():
            d = df[df["operation"] == operation].set_index("model").reindex(table["model"])
            shown[f"{title} ({unit})"] = [f"{v * scale[unit]:.1f}" for v in d["median_seconds_per_call"]]
        n = {op: int(df[df["operation"] == op]["n_calls"].iloc[0]) for op in OPERATIONS}
        parts += ["## Use time, median of repeated runs", "",
                  f"{n['pair']:,} random word pairs, {n['neighbours']:,} queries over the whole vocabulary, "
                  f"{n['classify']:,} wisesight test texts; {int(df['repeats'].iloc[0])} repeats after a warm-up.", "",
                  to_markdown(shown), ""]  # fmt: skip
    (out_dir / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.md'}")


def main() -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "timing")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--w", type=int, default=11)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds to train with --train")
    parser.add_argument("--seed", type=int, default=0, help="seed of the models measured at use time")
    parser.add_argument("--k", type=int, default=16, help="active bits of the binary codes")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--glove-epochs", type=int, default=50)
    parser.add_argument("--train", action="store_true", help="train every model on one thread first")
    parser.add_argument("--reuse", action="store_true",
                        help="with --train: keep the models (and their saved times) already in --models-dir")  # fmt: skip
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--pairs", type=int, default=1_000_000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    out_dir = args.results_dir / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "machine.json").write_text(json.dumps(machine_spec(), indent=2), encoding="utf-8")
    corpus = Corpus.load(args.data_dir / "processed")

    if args.train:
        train_all(corpus, args.models_dir, args.w, args.seeds, args.epochs, args.glove_epochs, args.reuse,
                  out_dir / "train.csv")  # fmt: skip
    if not args.skip_inference:
        wisesight = load_wisesight(
            args.data_dir / "raw" / "wisesight", cache=args.data_dir / "processed" / "wisesight_tokens.json"
        )
        with single_thread():
            inference = measure(corpus, args.models_dir, args.w, args.seed, args.k, wisesight,
                                args.pairs, args.queries, args.repeats)  # fmt: skip
        inference.to_csv(out_dir / "inference.csv", index=False)
        print(f"wrote {out_dir / 'inference.csv'}")
    write_summary(out_dir)


if __name__ == "__main__":
    main()
