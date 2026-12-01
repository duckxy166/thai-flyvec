"""Black-and-white figures of the conference paper (issue #72), from the result files.

    python scripts/make_paper_figures.py        # docs/paper/figures/*.png

The template allows no colour, so every series is told apart by its marker,
line style or hatch.

- `workflow.png`: the pipeline, drawn from the settings of the experiments
- `flyvec.png`: the network and how a word gets its code
- `similarity_vs_k.png`: Spearman rho against the hash length k at w = 11
  (`results/raw_results.csv`, GloVe from `results/analysis/glove_main.csv`)
- `frequency.png`: TH-SimLex-999 rho by the frequency of the rarer word of a
  pair (`results/analysis/frequency.csv`)
- `timing.png`: time per operation at use time (`results/timing/inference.csv`),
  if that file exists
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MM = 1 / 25.4
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "savefig.dpi": 400,
        "mathtext.fontset": "stix",
    }
)
DATASETS = {"th-simlex-999": "TH-SimLex-999", "th-wordsim-353": "TH-WordSim-353"}


def _box(ax, x, y, w, h, title, lines=(), fill="white", title_size=8, text_size=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=0.7,
                                edgecolor="black", facecolor=fill))  # fmt: skip
    top = y + h - 3.6
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 4.2 - 3.3 * i, line, ha="center", va="center", fontsize=text_size)


def _arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="black",
                                 shrinkA=0, shrinkB=0))  # fmt: skip


def workflow(path: Path) -> None:
    """The four stages, left to right, in mm on a 170 x 52 canvas."""
    fig, ax = plt.subplots(figsize=(170 * MM, 52 * MM))
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 52)
    ax.axis("off")
    grey = "0.9"
    _box(ax, 0, 12, 31, 28, "1. Data collection",
         ["Thai Wikipedia", "(20231101 dump)", "22,475 articles", "sampled with", "a fixed seed"], fill=grey)  # fmt: skip
    _box(ax, 37, 10, 34, 32, "2. Data preparation",
         ["remove wiki markup", "split sentences", "newmm word", "segmentation", "20,000-word vocabulary",
          "10.0 M tokens"], fill=grey)  # fmt: skip
    ax.add_patch(FancyBboxPatch((77, 1), 44, 50, boxstyle="round,pad=0,rounding_size=1.2", linewidth=0.7,
                                edgecolor="black", facecolor=grey))  # fmt: skip
    ax.text(99, 47.4, "3. Embedding techniques", ha="center", va="center", fontsize=8, fontweight="bold")
    models = [("FlyVec", "400-bit code, top-k cells"), ("word2vec", "skip-gram, 300-d"),
              ("word2vec binary", "top-k of 300 values"), ("GloVe", "co-occurrence, 300-d"),
              ("fastText", "subword skip-gram, 300-d")]  # fmt: skip
    for i, (name, detail) in enumerate(models):
        y = 36.4 - 8.5 * i
        ax.add_patch(FancyBboxPatch((79.5, y), 39, 7.3, boxstyle="round,pad=0,rounding_size=0.8", linewidth=1.2 if i == 0 else 0.6,
                                    edgecolor="black", facecolor="white"))  # fmt: skip
        ax.text(99, y + 4.9, name, ha="center", va="center", fontsize=7, fontweight="bold")
        ax.text(99, y + 2.0, detail, ha="center", va="center", fontsize=6.2)
    ax.add_patch(FancyBboxPatch((127, 1), 43, 50, boxstyle="round,pad=0,rounding_size=1.2", linewidth=0.7,
                                edgecolor="black", facecolor=grey))  # fmt: skip
    ax.text(148.5, 47.4, "4. Evaluation", ha="center", va="center", fontsize=8, fontweight="bold")
    tasks = [("Word similarity", "TH-SimLex-999, WordSim-353"), ("Text classification", "wisesight, prachathai-67k"),
             ("Time and memory", "training and use time"), ("Significance tests", "multi-bootstrap, Holm"),
             ("Exploratory analysis", "rare words, OOV, topics")]  # fmt: skip
    for i, (name, detail) in enumerate(tasks):
        y = 36.4 - 8.5 * i
        ax.add_patch(FancyBboxPatch((129.5, y), 38, 7.3, boxstyle="round,pad=0,rounding_size=0.8", linewidth=0.6,
                                    edgecolor="black", facecolor="white"))  # fmt: skip
        ax.text(148.5, y + 4.9, name, ha="center", va="center", fontsize=7, fontweight="bold")
        ax.text(148.5, y + 2.0, detail, ha="center", va="center", fontsize=6.2)
    for x0, x1 in ((31, 37), (71, 77), (121, 127)):
        _arrow(ax, (x0 + 0.4, 26), (x1 - 0.4, 26))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def flyvec_network(path: Path) -> None:
    """Projection neurons (context and target halves), Kenyon cells, and the top-k code."""
    fig, ax = plt.subplots(figsize=(82 * MM, 56 * MM))
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 56)
    ax.axis("off")
    rng = np.random.default_rng(3)
    context_y = np.linspace(51, 31, 7)
    target_y = np.linspace(24, 4, 7)
    cells_y = np.linspace(49, 7, 9)
    active_context, active_target = {1, 3, 4}, {2}
    winners = {2, 5}
    for ys, active in ((context_y, active_context), (target_y, active_target)):
        for i, y in enumerate(ys):
            on = i in active
            ax.add_patch(plt.Circle((20, y), 1.5, facecolor="black" if on else "white", edgecolor="black", linewidth=0.6))
            for j, cy in enumerate(cells_y):
                if on and (j in winners or rng.random() < 0.35):
                    ax.plot([21.5, 46.5], [y, cy], color="black" if j in winners else "0.6",
                            linewidth=0.7 if j in winners else 0.3, zorder=0)  # fmt: skip
    for j, cy in enumerate(cells_y):
        on = j in winners
        ax.add_patch(plt.Circle((48, cy), 1.5, facecolor="black" if on else "white", edgecolor="black", linewidth=0.6))
        ax.text(66, cy, "1" if on else "0", ha="center", va="center", fontsize=7.5, fontweight="bold" if on else "normal")
        _arrow(ax, (50.5, cy), (63.5, cy)) if on else ax.plot([50.5, 63.5], [cy, cy], color="0.7", linewidth=0.3)
    ax.add_patch(plt.Rectangle((63.8, 4.2), 4.4, 47.6, fill=False, linewidth=0.6))
    ax.text(9, 41, "context\nwords\n(bag of\nwords)", ha="center", va="center", fontsize=6.8)
    ax.text(9, 14, "target\nword\n(one-hot)", ha="center", va="center", fontsize=6.8)
    ax.text(20, 54.6, "2 × 20,000 inputs", ha="center", va="center", fontsize=6.8)
    ax.text(45, 54.6, "400 Kenyon cells", ha="center", va="center", fontsize=6.8)
    ax.text(57, 1.6, "top-k most active win", ha="center", va="center", fontsize=6.8)
    ax.text(70, 54.6, "binary code", ha="center", va="center", fontsize=6.8)
    ax.text(76, 28, "k ones,\n400 − k\nzeros", ha="center", va="center", fontsize=6.8)
    ax.text(31, 1.6, "weights W", ha="center", va="center", fontsize=6.8)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def _mean_std(df: pd.DataFrame, keys) -> pd.DataFrame:
    return df.groupby(keys, dropna=False)["value"].agg(["mean", "std"]).reset_index()


def similarity_vs_k(results_dir: Path, path: Path, w: int = 11) -> None:
    raw = pd.read_csv(results_dir / "raw_results.csv")
    raw = raw[(raw["w"] == w) & (raw["metric"] == "rho") & (raw["pairs"] == "common")]
    glove = pd.read_csv(results_dir / "analysis" / "glove_main.csv")
    glove = glove[(glove["w"] == w) & (glove["metric"] == "rho")]
    fig, axes = plt.subplots(1, 2, figsize=(170 * MM, 58 * MM), sharey=True)
    binary = {"flyvec": ("FlyVec (400 bits)", "o", "-", "black"), "word2vec_binary": ("word2vec binary (300 bits)", "s", "--", "black")}
    dense = {"fasttext": ("fastText", (0, (1, 1))), "word2vec": ("word2vec", (0, (4, 1.5))), "glove": ("GloVe", (0, (4, 1, 1, 1)))}
    for ax, (task, title) in zip(axes, DATASETS.items()):
        d = raw[raw["task"] == task]
        for model, (name, marker, style, colour) in binary.items():
            g = _mean_std(d[d["model"] == model], ["k"]).sort_values("k")
            ax.errorbar(g["k"], g["mean"], yerr=g["std"], marker=marker, linestyle=style, color=colour, markersize=3.5,
                        linewidth=0.9, capsize=2, markerfacecolor="white" if model == "word2vec_binary" else "black",
                        label=name)  # fmt: skip
        for model, (name, style) in dense.items():
            source = glove if model == "glove" else d
            value = source[(source["model"] == model) & (source["task"] == task)]["value"].mean()
            ax.axhline(value, linestyle=style, color="0.35", linewidth=0.9, label=f"{name} (300-d float)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
        ax.set_xlabel("hash length k (number of active bits)")
        ax.set_title(title, fontsize=8)
        ax.grid(color="0.85", linewidth=0.4)
    axes[0].set_ylabel("Spearman ρ")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(pad=0.4, rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, fontsize=6.8, frameon=False, loc="lower center", ncol=5, columnspacing=1.6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def frequency(results_dir: Path, path: Path, task: str = "th-simlex-999") -> None:
    df = pd.read_csv(results_dir / "analysis" / "frequency.csv")
    df = df[(df["task"] == task) & df["group"].isin(["rare", "mid", "frequent"])].rename(columns={"rho": "value"})
    series = [("flyvec", 16, "FlyVec k = 16", "black", None), ("word2vec_binary", 16, "word2vec binary k = 16", "white", "////"),
              ("glove", None, "GloVe", "0.75", None), ("word2vec", None, "word2vec", "white", None),
              ("fasttext", None, "fastText", "0.45", None)]  # fmt: skip
    groups = ["rare", "mid", "frequent"]
    fig, ax = plt.subplots(figsize=(82 * MM, 54 * MM))
    width = 0.16
    for i, (model, k, name, colour, hatch) in enumerate(series):
        d = df[(df["model"] == model) & ((df["k"] == k) if k else df["k"].isna())]
        g = _mean_std(d, ["group"]).set_index("group").reindex(groups)
        x = np.arange(len(groups)) + (i - 2) * width
        ax.bar(x, g["mean"], width, yerr=g["std"], color=colour, edgecolor="black", linewidth=0.5, hatch=hatch,
               error_kw={"linewidth": 0.5, "capsize": 1.2}, label=name)  # fmt: skip
    sizes = df[(df["seed"] == df["seed"].min()) & (df["model"] == "flyvec")].drop_duplicates("group").set_index("group")
    labels = [f"{g}\n({int(sizes.loc[g, 'min_count'])}–{int(sizes.loc[g, 'max_count'])})" for g in groups]
    ax.set_xticks(np.arange(len(groups)), labels)
    ax.set_xlabel("corpus count of the rarer word of the pair")
    ax.set_ylabel("Spearman ρ")
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left", columnspacing=1.0, handlelength=1.5)
    ax.grid(axis="y", color="0.85", linewidth=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def timing(results_dir: Path, path: Path) -> bool:
    source = results_dir / "timing" / "inference.csv"
    if not source.exists():
        return False
    df = pd.read_csv(source)
    names = {"flyvec": "FlyVec (400 bits)", "word2vec_binary": "word2vec binary (300 bits)", "word2vec": "word2vec (300 floats)",
             "glove": "GloVe (300 floats)", "fasttext": "fastText (300 floats)"}  # fmt: skip
    panels = [("pair", "word-pair similarity (ns)", 1e9), ("neighbours", "10 nearest words (µs)", 1e6)]
    models = [m for m in names if m in set(df["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(82 * MM, 34 * MM), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, (operation, title, scale) in zip(axes, panels):
        d = df[df["operation"] == operation].set_index("model").reindex(models)
        values = d["median_seconds_per_call"] * scale
        colours = ["black" if kind == "binary" else "0.75" for kind in d["kind"]]
        ax.barh(y, values, color=colours, edgecolor="black", linewidth=0.5, height=0.7)
        for yi, value in zip(y, values):
            ax.text(value + values.max() * 0.02, yi, f"{value:,.0f}", ha="left", va="center", fontsize=6)
        ax.set_yticks(y, [names[m] for m in models], fontsize=6.5)
        ax.set_xlabel(title, fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6)
        ax.set_xlim(0, values.max() * 1.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "paper" / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    workflow(args.out_dir / "workflow.png")
    flyvec_network(args.out_dir / "flyvec.png")
    similarity_vs_k(args.results_dir, args.out_dir / "similarity_vs_k.png")
    frequency(args.results_dir, args.out_dir / "frequency.png")
    made = ["workflow", "flyvec", "similarity_vs_k", "frequency"]
    if timing(args.results_dir, args.out_dir / "timing.png"):
        made.append("timing")
    print(f"wrote {', '.join(made)} in {args.out_dir}")


if __name__ == "__main__":
    main()
