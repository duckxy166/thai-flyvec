"""Run the pipeline scripts end to end on a tiny corpus (no downloads)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

TEXT = [
    "แมวกินปลา แมวนอนบนเตียง หมากินกระดูก หมาเห่าเสียงดัง",
    "รถยนต์วิ่งบนถนน รถไฟวิ่งบนราง ถนนในกรุงเทพมหานครมีรถมาก",
    "อาหารอร่อยมาก ร้านอาหารนี้อร่อย กาแฟร้อนหอม ชาเย็นหวาน",
]


def run(script: str, *args: str) -> None:
    spec = importlib.util.spec_from_file_location(script, SCRIPTS / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv, sys.argv = sys.argv, [script, *args]
    try:
        module.main()
    finally:
        sys.argv = argv


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    raw = root / "raw"
    (raw / "wisesight").mkdir(parents=True)
    with open(raw / "thwiki_subset.jsonl", "w", encoding="utf-8") as f:
        for i in range(60):
            article = {"id": str(i), "title": f"บทความ {i}", "text": "'''หัวข้อ''' " + TEXT[i % 3]}
            f.write(json.dumps(article, ensure_ascii=False) + "\n")
    (root / "eval").mkdir()
    pairs = "แมว,หมา,7\nรถยนต์,ถนน,6\nอาหาร,อร่อย,8\nแมว,ถนน,1\nกาแฟ,ชา,8\nปลา,รถไฟ,0.5\nแมว,ยีราฟ,3\n"
    for name in ("th-wordsim-353.csv", "th-simlex-999.csv"):
        (root / "eval" / name).write_text(pairs, encoding="utf-8")
    texts = [("อาหารอร่อยมาก", 0), ("ร้านนี้แย่", 2), ("กาแฟหอม", 0), ("รถติดแย่", 2), ("ไปไหนดี", 3)]
    for split in ("train", "validation", "test"):
        rows = [{"texts": t, "category": c} for t, c in texts * 4]
        (raw / "wisesight" / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
        )
    run("preprocess_corpus", "--input", str(raw / "thwiki_subset.jsonl"),
        "--out-dir", str(root / "processed"), "--max-tokens", "300", "--workers", "1")  # fmt: skip
    return root


def test_preprocess_stops_at_token_budget(data_dir):
    stats = json.loads((data_dir / "processed" / "stats.json").read_text(encoding="utf-8"))
    assert 300 <= stats["n_tokens"] < 400
    assert stats["n_articles"] == len((data_dir / "processed" / "articles_used.txt").read_text(encoding="utf-8").splitlines())
    assert stats["n_articles"] < 60


def test_experiments_and_summary(data_dir, tmp_path):
    models, results = tmp_path / "models", tmp_path / "results"
    common = ["--data-dir", str(data_dir), "--models-dir", str(models)]
    run("run_experiments", *common, "--results-dir", str(results), "--w", "5", "--seeds", "0", "1",
        "--epochs", "1", "--workers", "1")  # fmt: skip

    raw = pd.read_csv(results / "raw_results.csv")
    assert set(raw.model) == {"flyvec", "word2vec_binary", "word2vec", "fasttext", "fasttext_subword"}
    assert set(raw.task) == {"th-wordsim-353", "th-simlex-999", "wisesight"}
    assert set(raw.k.dropna()) == {4, 8, 16, 32, 64}
    oov = raw[(raw.metric == "oov_ratio") & (raw.model == "word2vec")].value
    assert (oov > 0).all()  # "ยีราฟ" is not in the corpus
    resources = pd.read_csv(results / "resources.csv")
    assert len(resources) == 3 * 2
    assert (resources.size_mb > 0).all()
    assert (results / "machine.json").exists()

    run("summarize_results", "--results-dir", str(results), "--w", "5", "--k", "16")
    assert "FlyVec" in (results / "summary.md").read_text(encoding="utf-8")
    assert len(list((results / "figures").glob("*.png"))) == 8

    # the reuse path loads the saved models instead of training again
    run("run_experiments", *common, "--results-dir", str(tmp_path / "again"), "--w", "5", "--seeds", "0",
        "--epochs", "1", "--reuse", "--skip-sentiment")  # fmt: skip
    again = pd.read_csv(tmp_path / "again" / "raw_results.csv")
    assert "wisesight" not in set(again.task)


def test_significance_from_saved_models(data_dir, tmp_path):
    models, results = tmp_path / "models", tmp_path / "results"
    common = ["--data-dir", str(data_dir), "--models-dir", str(models), "--results-dir", str(results)]
    run("run_experiments", *common, "--w", "5", "--seeds", "0", "1", "--epochs", "1", "--workers", "1",
        "--skip-sentiment")  # fmt: skip
    run("run_significance", *common, "--w", "5", "--seeds", "0", "1", "--skip-topic", "--n-boot", "40")

    out = results / "significance"
    data = np.load(out / "predictions.npz")
    assert list(data["seeds"]) == [0, 1]
    assert data["th-simlex-999/flyvec_k8"].shape == (2, len(data["th-simlex-999/gold"]))
    assert data["wisesight/word2vec"].shape == (2, len(data["wisesight/gold"]))
    assert "prachathai/gold" not in data

    table = pd.read_csv(out / "comparisons.csv")
    assert set(table.task) == {"th-simlex-999", "th-wordsim-353", "wisesight"}
    # FlyVec at 3 hash lengths against binarized word2vec, word2vec and fastText (no GloVe model here)
    assert len(table) == 3 * 3 * 3
    assert set(table.model_b) == {"word2vec_binary_k8", "word2vec_binary_k16", "word2vec_binary_k32",
                                  "word2vec", "fasttext"}  # fmt: skip
    assert set(table.verdict) <= {"FlyVec better", "FlyVec worse", "no significant difference"}
    assert "TH-SimLex-999" in (out / "summary.md").read_text(encoding="utf-8")

    # the saved predictions are enough to resample again
    (out / "comparisons.csv").unlink()
    run("run_significance", "--results-dir", str(results), "--summarize-only", "--n-boot", "20")
    assert (out / "comparisons.csv").exists()


def test_timing_trains_on_one_thread_and_measures_use_time(data_dir, tmp_path):
    models, results = tmp_path / "models", tmp_path / "results"
    run("run_timing", "--data-dir", str(data_dir), "--models-dir", str(models), "--results-dir", str(results),
        "--w", "5", "--seeds", "0", "--epochs", "1", "--glove-epochs", "2", "--train",
        "--pairs", "300", "--queries", "5", "--repeats", "2")  # fmt: skip

    out = results / "timing"
    train = pd.read_csv(out / "train.csv")
    assert list(train.model) == ["flyvec", "word2vec", "fasttext", "glove"]
    assert (train.threads == 1).all() and (train.train_minutes > 0).all()

    inference = pd.read_csv(out / "inference.csv")
    assert set(inference.model) == {"flyvec", "word2vec_binary", "word2vec", "glove", "fasttext"}
    assert set(inference.operation) == {"pair", "neighbours", "classify"}
    assert (inference.median_seconds_per_call > 0).all()
    table_mb = inference.drop_duplicates("model").set_index("model").table_mb
    assert table_mb["flyvec"] < table_mb["word2vec"] / 20  # 7 words of 64 bits against 300 float32
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "times FlyVec" in summary and "400 bits" in summary
    assert (out / "machine.json").exists()

    # --reuse keeps the saved models and their times instead of training again
    run("run_timing", "--data-dir", str(data_dir), "--models-dir", str(models), "--results-dir", str(results),
        "--w", "5", "--seeds", "0", "--train", "--reuse", "--skip-inference")  # fmt: skip
    again = pd.read_csv(out / "train.csv")
    assert list(again.train_minutes) == list(train.train_minutes)


def test_thai_output_survives_a_non_utf8_pipe(data_dir, tmp_path):
    """Redirected output on Windows uses the ANSI code page; the scripts must still print Thai."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "train_flyvec.py"), "--corpus", str(data_dir / "processed"),
         "--models-dir", str(tmp_path / "models"), "--epochs", "1", "--cells", "40", "--k", "4",
         "--words", "แมว"],  # fmt: skip
        capture_output=True,
        env=os.environ | {"PYTHONIOENCODING": "ascii"},
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert "แมว: " in result.stdout.decode("utf-8")


def test_train_scripts(data_dir, tmp_path, capsys):
    models = tmp_path / "models"
    common = ["--corpus", str(data_dir / "processed"), "--models-dir", str(models), "--epochs", "1"]
    run("train_flyvec", *common, "--cells", "40", "--k", "4", "--words", "แมว", "ยีราฟ")
    run("train_baselines", *common, "--model", "word2vec", "--workers", "1", "--words", "แมว")
    out = capsys.readouterr().out
    assert "ยีราฟ: (OOV)" in out
    assert (models / "flyvec_w11_s0.npz").exists()
    assert (models / "flyvec_w11_s0.json").exists()
    assert (models / "word2vec_w11_s0.kv").exists()
