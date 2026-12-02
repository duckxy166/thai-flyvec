"""The result tables of the conference paper, from the result files (issue #72).

    python scripts/make_paper_tables.py            # docs/paper/tables.md
    python scripts/make_paper_tables.py --check    # also fail if paper.md has a different row

`docs/paper/paper.md` holds its tables as text, so that it can be read and
edited on its own. This script writes the same tables from the CSV files in
`results/`, and `--check` verifies that every row it makes is in `paper.md`
word for word, so a number in the paper cannot drift from the results.

- `main`: every model on the four test sets at w = 11, mean ± SD over seeds
  (`raw_results.csv`, `analysis/glove_main.csv`, `analysis/topic.csv`)
- `window`: the best FlyVec hash length against word2vec for w = 5, 11, 15
  (`raw_results.csv`)
- `significance`: FlyVec minus each baseline with the 95% interval, `*` when
  the Holm-adjusted p-value is below 0.05 (`significance/comparisons.csv`)
- `time`: training minutes on one thread and time per operation at use time
  (`timing/train.csv`, `timing/inference.csv`)
- `oov`: wisesight macro-F1 by the share of out-of-vocabulary tokens
  (`analysis/oov.csv`)
- `neighbours`: the 3 nearest words of four queries under FlyVec and word2vec
  (seed 0). It needs the trained models; without them the copy saved in
  `docs/paper/tables_neighbours.md` is used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K_VALUES = (8, 16, 32)
MINUS = "−"
LABELS = {"flyvec": "FlyVec", "word2vec_binary": "word2vec binary", "word2vec": "word2vec", "glove": "GloVe",
          "fasttext": "fastText"}  # fmt: skip
ROWS = [("flyvec", k) for k in K_VALUES] + [("word2vec_binary", k) for k in K_VALUES] + [
    ("word2vec", None), ("glove", None), ("fasttext", None)]  # fmt: skip
BYTES_PER_WORD = {"flyvec": "50", "word2vec_binary": "38", "word2vec": "1,200", "glove": "1,200", "fasttext": "1,200"}


def label(model: str, k=None) -> str:
    return f"{LABELS[model]} *k* = {int(k)}" if k is not None and not pd.isna(k) else LABELS[model]


def signed(value: float, digits: int = 3) -> str:
    text = f"{abs(value):.{digits}f}"
    return (MINUS if value < 0 else "+") + text


def _pick(df: pd.DataFrame, model: str, k) -> pd.DataFrame:
    d = df[df["model"] == model]
    return d[d["k"] == k] if k is not None else d[d["k"].isna()]


def _markdown(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def main_table(results: Path, w: int = 11) -> list[str]:
    raw = pd.read_csv(results / "raw_results.csv")
    raw = raw[raw["w"] == w]
    glove = pd.read_csv(results / "analysis" / "glove_main.csv")
    both = pd.concat([raw, glove[glove["w"] == w]], ignore_index=True)
    topic = pd.read_csv(results / "analysis" / "topic.csv")
    columns = [("th-simlex-999", "rho"), ("th-wordsim-353", "rho"), ("wisesight", "macro_f1")]
    stats = {}  # (row, column) -> (mean, sd)
    for model, k in ROWS:
        d = _pick(both, model, k)
        for c, (task, metric) in enumerate(columns):
            v = d[(d["task"] == task) & (d["metric"] == metric)]
            v = v[v["pairs"].fillna("").isin(["", "common"])]["value"]
            stats[(model, k), c] = (v.mean(), v.std())
        v = _pick(topic[topic["w"] == w], model, k)["macro_f1"]
        stats[(model, k), 3] = (v.mean(), v.std())
    rows = []
    for model, k in ROWS:
        group = [r for r in ROWS if (r[1] is None) == (k is None)]  # binary codes or dense vectors
        cells = [label(model, k), BYTES_PER_WORD[model]]
        for c in range(4):
            mean, sd = stats[(model, k), c]
            text = f"{mean:.3f} ± {sd:.3f}"
            best = max(round(stats[r, c][0], 3) for r in group)
            cells.append(f"**{text}**" if round(mean, 3) == best else text)
        rows.append(cells)
    header = ["Model", "Bytes per word", "TH-SimLex-999 ρ", "TH-WordSim-353 ρ", "Wisesight macro-F1",
              "prachathai-67k macro-F1"]  # fmt: skip
    return _markdown(header, rows)


def significance_table(results: Path) -> list[str]:
    df = pd.read_csv(results / "significance" / "comparisons.csv")
    tasks = ["th-simlex-999", "th-wordsim-353", "wisesight", "prachathai"]
    tasks = [t for t in tasks if t in set(df["task"])]
    titles = {"th-simlex-999": "TH-SimLex-999 ρ", "th-wordsim-353": "TH-WordSim-353 ρ",
              "wisesight": "Wisesight macro-F1", "prachathai": "prachathai-67k macro-F1"}  # fmt: skip
    rows = []
    for k in K_VALUES:
        for baseline in (f"word2vec_binary_k{k}", "word2vec", "glove", "fasttext"):
            name = LABELS[baseline.split("_k")[0]]
            cells = [f"*k* = {k} vs. {name}"]
            for task in tasks:
                d = df[(df["task"] == task) & (df["model_a"] == f"flyvec_k{k}") & (df["model_b"] == baseline)]
                if d.empty:
                    cells.append("")
                    continue
                r = d.iloc[0]
                star = "\\*" if r["p_holm"] < 0.05 else ""
                cells.append(f"{signed(r['diff'])}{star} [{signed(r['ci_low'])}, {signed(r['ci_high'])}]")
            rows.append(cells)
    return _markdown(["FlyVec vs. baseline"] + [titles[t] for t in tasks], rows)


def time_table(results: Path) -> list[str]:
    train = pd.read_csv(results / "timing" / "train.csv")
    use = pd.read_csv(results / "timing" / "inference.csv")
    minutes = train.groupby("model")["train_minutes"].agg(["mean", "std"])
    fly = minutes.loc["flyvec", "mean"]
    scale = {"pair": 1e9, "neighbours": 1e6, "classify": 1e6}
    rows = []
    for model in ("flyvec", "word2vec_binary", "word2vec", "glove", "fasttext"):
        source = "word2vec" if model == "word2vec_binary" else model  # the codes come from the word2vec model
        mean, sd = minutes.loc[source]
        cells = [LABELS[model], f"{mean:.1f} ± {sd:.1f}", f"{mean / fly:.1f}"]
        d = use[use["model"] == model].set_index("operation")
        kind, width = d["kind"].iloc[0], int(d["width"].iloc[0])
        cells.append(f"{width} bits" if kind == "binary" else f"{width} float32")
        cells += [f"{d.loc[op, 'median_seconds_per_call'] * scale[op]:.1f}" for op in ("pair", "neighbours", "classify")]
        rows.append(cells)
    header = ["Model", "Training (min)", "× FlyVec", "Stored per word", "Pair similarity (ns)", "10 nearest words (µs)",
              "Classify a text (µs)"]  # fmt: skip
    return _markdown(header, rows)


def window_table(results: Path) -> list[str]:
    """Best FlyVec hash length against word2vec for every window size."""
    raw = pd.read_csv(results / "raw_results.csv")
    raw = raw[(raw["metric"] == "rho") & (raw["pairs"] == "common")]
    rows = []
    for w in sorted(raw["w"].unique()):
        cells = [str(int(w))]
        for task in ("th-simlex-999", "th-wordsim-353"):
            d = raw[(raw["w"] == w) & (raw["task"] == task)]
            fly = d[d["model"] == "flyvec"].groupby("k")["value"].mean()
            dense = d[d["model"] == "word2vec"]["value"].mean()
            cells += [f"{fly.max():.3f} ({int(fly.idxmax())})", f"{dense:.3f}", f"{100 * fly.max() / dense:.0f}%"]
        rows.append(cells)
    header = ["*w*", "FlyVec SimLex (*k*)", "word2vec", "ratio", "FlyVec WordSim (*k*)", "word2vec", "ratio"]
    return _markdown(header, rows)


def oov_table(results: Path, k: int = 16) -> list[str]:
    df = pd.read_csv(results / "analysis" / "oov.csv")
    groups = ["0%", "0-10%", "10-20%", ">20%"]
    sizes = df[df["seed"] == df["seed"].min()].drop_duplicates("group").set_index("group")["n_texts"]
    rows = []
    for model, kk in [("flyvec", k), ("word2vec_binary", k), ("word2vec", None), ("glove", None), ("fasttext", None),
                      ("fasttext_subword", None)]:  # fmt: skip
        d = _pick(df, model, kk)
        if d.empty:
            continue
        name = "fastText + subwords" if model == "fasttext_subword" else label(model, kk)
        means = d.groupby("group")["macro_f1"].mean()
        rows.append([name] + [f"{means[g]:.3f}" for g in groups])
    header = ["Model"] + [f"{g.replace('-', '–')} ({int(sizes[g])})" for g in groups]
    return _markdown(header, rows)


# English glosses of the Thai words in the nearest-word table.
GLOSS = {
    "ฟุตบอล": "football", "มะเร็ง": "cancer", "กีตาร์": "guitar", "รถยนต์": "car", "สโมสร": "club",
    "อาร์เจนตินา": "Argentina", "เอฟเอคัพ": "FA Cup", "ฟุตซอล": "futsal", "วอลเลย์บอล": "volleyball",
    "โรค": "disease", "อักเสบ": "inflamed", "เซลล์": "cell", "โรคมะเร็ง": "cancer, the disease", "เต้านม": "breast",
    "ต่อมลูกหมาก": "prostate", "ร้องเพลง": "sing", "วง": "band", "ดนตรี": "music", "กีต้าร์": "guitar, other spelling",
    "คีย์บอร์ด": "keyboard", "เพอร์คัสชั่น": "percussion", "ที่สาม": "third", "จรวด": "rocket",
    "ปรับอากาศ": "air-conditioned", "รถจักรยานยนต์": "motorcycle", "suv": "SUV", "เมอร์เซเดส": "Mercedes",
}  # fmt: skip
QUERIES = ("ฟุตบอล", "มะเร็ง", "กีตาร์", "รถยนต์")


def neighbours_table(results: Path, models_dir: Path, data_dir: Path, w: int = 11, seed: int = 0, k: int = 16) -> list[str]:
    """The 3 nearest words of a few queries under FlyVec and word2vec; needs the trained models."""
    sys.path.insert(0, str(ROOT / "src"))
    from thai_flyvec import pipeline
    from thai_flyvec.preprocess import Corpus

    corpus = Corpus.load(data_dir / "processed")
    counts = dict(zip(corpus.words, corpus.counts))
    flyvec = pipeline.flyvec_embedding(pipeline.load_flyvec(models_dir, w, seed), corpus.words, k)
    w2v = pipeline.keyed_embedding(pipeline.load_keyed_vectors(models_dir, "word2vec", w, seed), corpus.words, "word2vec")

    def glossed(word: str) -> str:
        return f"{word} ({GLOSS[word]})" if word in GLOSS else word

    rows = []
    for query in QUERIES:
        cells = [f"{query} ({GLOSS[query]}, {int(counts[query]):,})"]
        cells += [", ".join(glossed(word) for word, _ in embed.nearest(query, 3)) for embed in (flyvec, w2v)]
        rows.append(cells)
    return _markdown(["Query (meaning, count)", f"FlyVec *k* = {k}", "word2vec"], rows)


TABLES = {"main": main_table, "window": window_table, "significance": significance_table, "time": time_table,
          "oov": oov_table}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "paper" / "tables.md")
    parser.add_argument("--paper", type=Path, default=ROOT / "docs" / "paper" / "paper.md")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models" / "lr0.3", help="for the nearest words")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--check", action="store_true", help="fail if a row is not in paper.md word for word")
    args = parser.parse_args()

    parts = ["# Tables of the paper", "",
             "Written by `scripts/make_paper_tables.py` from the files in `results/`. Do not edit.", ""]  # fmt: skip
    made = {}
    for name, fn in TABLES.items():
        try:
            made[name] = fn(args.results_dir)
        except FileNotFoundError as error:
            print(f"skipped {name}: {error.filename} is missing")
            continue
        parts += [f"## {name}", "", *made[name], ""]
    if (args.models_dir / "flyvec_w11_s0.npz").exists() and (args.models_dir / "word2vec_w11_s0.kv").exists():
        made["neighbours"] = neighbours_table(args.results_dir, args.models_dir, args.data_dir)
        (args.out.parent / "tables_neighbours.md").write_text("\n".join(made["neighbours"]) + "\n", encoding="utf-8")
    elif (args.out.parent / "tables_neighbours.md").exists():  # made earlier on a machine that had the models
        made["neighbours"] = (args.out.parent / "tables_neighbours.md").read_text(encoding="utf-8").splitlines()
    if "neighbours" in made:
        parts += ["## neighbours", "", *made["neighbours"], ""]
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {args.out} ({', '.join(made)})")

    if args.check:
        paper = set(line.strip() for line in args.paper.read_text(encoding="utf-8").splitlines())
        missing = [(name, line) for name, lines in made.items() for line in lines[2:] if line not in paper]
        absent = [name for name in TABLES if name not in made]
        if missing or absent:
            for name, line in missing:
                print(f"not in {args.paper.name} ({name}): {line}")
            sys.exit(f"{len(missing)} rows differ, tables that could not be made: {', '.join(absent) or 'none'}")
        print(f"all {sum(len(v) - 2 for v in made.values())} rows are in {args.paper.name}")


if __name__ == "__main__":
    main()
