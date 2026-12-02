"""The paper builder: reading `paper.md` and writing it into the conference template."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "paper" / "template_oral_english.docx"

spec = importlib.util.spec_from_file_location("build_paper", ROOT / "scripts" / "build_paper.py")
build_paper = importlib.util.module_from_spec(spec)
sys.modules["build_paper"] = build_paper
spec.loader.exec_module(build_paper)

SOURCE = """---
title: A small paper
authors: First Author^1^ and Second Author^1\\*^
affiliation: ^1^Department of Testing, Some University, Thailand
emails: Emails: a@example.ac.th
keywords: one, two
header: The 3^rd^ Test Conference 2030
---

## Abstract

A short abstract of seven words here.

## Introduction

First paragraph with a citation [1] and the Thai word แมว.
It continues on the next line.

Second paragraph with *W*~*μ*~ and 10^6^.

### Data

$$ *a* + *b* = *c* $$

- an item

Table: Scores of two models. {full}
| Model | ρ |
|---|---|
| FlyVec *k* = 8 | **0.392** |
| word2vec | 0.513 |

![The workflow.](fig.png){width=60}

## References

[1] A. Author, "A title," *A Journal*, vol. 1, 2020.
"""


def test_parse_inline_marks_nest_and_escape():
    runs = build_paper.parse_inline(r"plain **bold** *W*~*μ*~ 10^6^ 2 \* 3")
    assert ("plain ", frozenset()) in runs
    assert ("bold", frozenset({"bold"})) in runs
    assert ("W", frozenset({"italic"})) in runs
    assert ("μ", frozenset({"italic", "sub"})) in runs
    assert ("6", frozenset({"sup"})) in runs
    assert "".join(text for text, _ in runs) == "plain bold Wμ 106 2 * 3"


def test_parse_inline_leaves_an_unclosed_marker_alone():
    assert build_paper.parse_inline("5 * 3 and ~10") == [("5 * 3 and ~10", frozenset())]


def test_parse_paper_blocks():
    meta, blocks = build_paper.parse_paper(SOURCE)
    assert meta["title"] == "A small paper"
    assert meta["affiliation"] == ["^1^Department of Testing, Some University, Thailand"]
    kinds = [b["type"] for b in blocks]
    assert kinds == ["heading", "paragraph", "heading", "paragraph", "paragraph", "subheading", "equation",
                     "item", "table", "figure", "heading", "reference"]  # fmt: skip
    assert blocks[3]["text"].endswith("It continues on the next line.")  # wrapped lines are one paragraph
    table = blocks[8]
    assert table["caption"] == "Scores of two models." and table["options"] == {"full": True}
    assert table["rows"] == [["Model", "ρ"], ["FlyVec *k* = 8", "**0.392**"], ["word2vec", "0.513"]]
    figure = blocks[9]
    assert (figure["caption"], figure["path"], figure["options"]) == ("The workflow.", "fig.png", {"width": "60"})


@pytest.mark.skipif(not TEMPLATE.exists(), reason="the conference template is not in the repository")
def test_build_fills_the_template(tmp_path):
    docx = pytest.importorskip("docx")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1], color="black")
    fig.savefig(tmp_path / "fig.png")
    plt.close(fig)
    source = tmp_path / "paper.md"
    source.write_text(SOURCE, encoding="utf-8")

    stats = build_paper.build(source, TEMPLATE, tmp_path / "paper.docx")
    assert stats["figures"] == 1 and stats["tables"] == 1 and stats["references"] == 1
    assert stats["abstract_words"] == 7

    doc = docx.Document(str(tmp_path / "paper.docx"))
    texts = [p.text for p in doc.paragraphs]
    assert texts[0] == "A small paper"  # shown in capitals by its formatting
    assert doc.core_properties.title == "A small paper"
    assert doc.core_properties.author == "First Author and Second Author"
    assert "ABSTRACT" in texts and "I. Introduction" in texts and "A. Data" in texts and "References" in texts
    assert "Keywords – one, two" in texts
    assert "Table 1. Scores of two models." in texts and "Figure 1. The workflow." in texts
    assert "\ta + b = c\t(1)" in texts
    assert not any("Camera Ready" in t or "Formatting your paper" in t for t in texts)  # the sample text is gone
    assert doc.tables[0].cell(1, 1).text == "0.392"
    assert len(doc.inline_shapes) == 1

    # one-column title block, two-column body, the wide table in a one-column section of its own
    columns = [s._sectPr.xpath("./w:cols/@w:num") for s in doc.sections]
    assert columns == [[], ["2"], [], ["2"]]
    header = doc.sections[0].header.paragraphs[0]
    assert header.text == "The 3rd Test Conference 2030"  # replaces the template's sample header
    assert [r.text for r in header.runs if r.font.superscript] == ["rd"]
    assert not any(r.font.highlight_color for r in header.runs)

    thai = [r for p in doc.paragraphs for r in p.runs if r.text == "แมว"]
    assert thai and thai[0].font.name == "Tahoma"
    sub = [r for p in doc.paragraphs for r in p.runs if r.text == "μ"]
    assert sub and sub[0].font.subscript and sub[0].font.italic
