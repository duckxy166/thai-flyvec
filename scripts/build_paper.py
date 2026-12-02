"""Build the conference paper (.docx) from `docs/paper/paper.md` and the conference template (issue #72).

    python scripts/build_paper.py            # docs/paper/thai-flyvec-paper.docx
    python scripts/build_paper.py --pdf      # also a PDF next to it (needs LibreOffice) and its page count

The template (`docs/paper/template_oral_english.docx`) supplies the page
setup, the running header and the two sections: a one-column title block and a
two-column body. Its sample text is replaced by the paper. The formatting
follows the template's guidelines: 14 pt bold capitals for the title, 12 pt
authors, 10 pt Times New Roman body, centred bold capital major headings with a
blank line above and below, bold italic subheadings, 8 pt captions (below a
figure, above a table) and IEEE-style numbered references.

`paper.md` is Markdown with a few conventions:

- front matter between `---` lines: `title`, `authors`, `emails`, `note`,
  `keywords`, `header` (the running header, the conference name) and one
  `affiliation` line per affiliation
- `## Heading` is a major heading, numbered I, II, ... ; `## Abstract` and
  `## References` are not numbered; `### Heading` is a subheading (A, B, ...)
- inline `**bold**`, `*italic*`, `~subscript~`, `^superscript^`
- `$$ a + b = c $$` on its own line is a numbered equation
- `Table: caption` followed by a pipe table; `![caption](file.png){width=80}`
  is a figure, width in mm; add `{full}` to either for the full page width
- `[1] ...` lines under `## References`
- `- item` lines are a list
"""

from __future__ import annotations

import argparse
import copy
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "docs" / "paper"

BODY_PT = 10
SMALL_PT = 8
COLUMN_MM = 82.0  # the template's column width
FULL_MM = 170.0  # both columns and the gap between them
THAI = re.compile(r"[฀-๿]+")
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
UNNUMBERED = {"abstract", "references", "acknowledgment", "acknowledgments", "acknowledgement"}


# --- reading paper.md ----------------------------------------------------------------


def curly_quotes(text: str) -> str:
    """Straight double quotes to the opening and closing quotes of the IEEE style."""
    return re.sub(r'"([^"]*)"', "\u201c\\1\u201d", text)


def parse_inline(text: str, fmt: frozenset = frozenset()) -> list[tuple[str, frozenset]]:
    """Split text into `(text, {"bold", "italic", "sub", "sup"})` runs; markers nest."""
    markers = (("**", "bold"), ("*", "italic"), ("~", "sub"), ("^", "sup"))
    runs, plain, i = [], "", 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            plain += text[i + 1]
            i += 2
            continue
        for mark, name in markers:
            if text.startswith(mark, i):
                end = text.find(mark, i + len(mark))
                if end > i + len(mark) - 1 and end != i + len(mark):
                    if plain:
                        runs.append((plain, fmt))
                        plain = ""
                    runs += parse_inline(text[i + len(mark) : end], fmt | {name})
                    i = end + len(mark)
                    break
        else:
            plain += text[i]
            i += 1
            continue
    if plain:
        runs.append((plain, fmt))
    return runs


def _options(text: str) -> tuple[str, dict]:
    """Strip trailing `{key=value}` / `{flag}` groups from a line."""
    options = {}
    while True:
        match = re.search(r"\s*\{([^{}]*)\}\s*$", text)
        if not match:
            return text.strip(), options
        for part in match.group(1).split():
            key, _, value = part.partition("=")
            options[key] = value or True
        text = text[: match.start()]


def parse_paper(source: str) -> tuple[dict, list[dict]]:
    """Front matter and the list of blocks of `paper.md`."""
    lines = source.splitlines()
    meta: dict = {"affiliation": []}
    if lines and lines[0].strip() == "---":
        end = lines.index("---", 1)
        for line in lines[1:end]:
            if not line.strip():
                continue
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if key == "affiliation":
                meta["affiliation"].append(value)
            else:
                meta[key] = value
        lines = lines[end + 1 :]

    blocks, paragraph = [], []

    def flush():
        if paragraph:
            blocks.append({"type": "paragraph", "text": " ".join(paragraph)})
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("<!--"):
            flush()
        elif stripped.startswith("### "):
            flush()
            blocks.append({"type": "subheading", "text": stripped[4:].strip()})
        elif stripped.startswith("## "):
            flush()
            blocks.append({"type": "heading", "text": stripped[3:].strip()})
        elif stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            flush()
            blocks.append({"type": "equation", "text": stripped[2:-2].strip()})
        elif stripped.startswith("Table:"):
            flush()
            caption, options = _options(stripped[len("Table:") :])
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append({"type": "table", "caption": caption, "rows": rows, "options": options})
            continue
        elif stripped.startswith("!["):
            flush()
            rest, options = _options(stripped)
            match = re.fullmatch(r"!\[(.*)\]\(([^)]+)\)", rest)
            if not match:
                raise ValueError(f"cannot read the figure line: {stripped[:60]}")
            blocks.append({"type": "figure", "caption": match.group(1), "path": match.group(2), "options": options})
        elif re.match(r"\[\d+\]\s", stripped):
            flush()
            blocks.append({"type": "reference", "text": stripped})
        elif stripped.startswith("- "):
            flush()
            blocks.append({"type": "item", "text": stripped[2:].strip()})
        else:
            paragraph.append(stripped)
        i += 1
    flush()
    return meta, blocks


# --- writing the .docx ---------------------------------------------------------------


class PaperWriter:
    def __init__(self, template: Path, figure_dir: Path):
        from docx import Document

        self.doc = Document(str(template))
        self.figure_dir = figure_dir
        body = self.doc.element.body
        self.final_sect = body[-1]
        if not self.final_sect.tag.endswith("}sectPr"):
            raise ValueError("the template does not end with section properties")
        self.title_break = None  # the paragraph that ends the one-column title section
        for child in list(body):
            if child is self.final_sect:
                continue
            if self.title_break is None and child.tag.endswith("}p") and child.xpath("./w:pPr/w:sectPr"):
                self.title_break = child
                for run in child.xpath("./w:r"):
                    child.remove(run)
                continue
            body.remove(child)
        if self.title_break is None:
            raise ValueError("the template has no title section")
        self.in_title = True
        self.in_abstract = False
        self.n_heading = self.n_sub = self.n_equation = self.n_figure = self.n_table = 0
        self.first_paragraph = True  # the first paragraph of a section is not indented

    # -- low level --

    def paragraph(self, runs=(), align="both", size=BODY_PT, indent=False, keep_next=False, left_mm=None,
                  hanging_mm=None, bold=False, italic=False, caps=False):  # fmt: skip
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Mm, Pt

        p = self.doc.add_paragraph()
        if self.in_title:
            self.title_break.addprevious(p._p)
        fmt = p.paragraph_format
        fmt.alignment = {"both": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                         "left": WD_ALIGN_PARAGRAPH.LEFT}[align]  # fmt: skip
        fmt.space_before = fmt.space_after = Pt(0)
        fmt.keep_with_next = keep_next
        if indent:
            fmt.first_line_indent = Mm(4.5)
        if left_mm is not None:
            fmt.left_indent = Mm(left_mm)
        if hanging_mm is not None:
            fmt.first_line_indent = Mm(-hanging_mm)
        if isinstance(runs, str):
            runs = parse_inline(curly_quotes(runs))
        for text, marks in runs:
            self.add_runs(p, text, marks, size, bold, italic, caps)
        return p

    def add_runs(self, p, text, marks=frozenset(), size=BODY_PT, bold=False, italic=False, caps=False):
        """Add text to a paragraph; Thai words get a font that has Thai letters."""
        from docx.oxml.ns import qn
        from docx.shared import Pt

        pos = 0
        pieces = []
        for match in THAI.finditer(text):
            if match.start() > pos:
                pieces.append((text[pos : match.start()], False))
            pieces.append((match.group(), True))
            pos = match.end()
        if pos < len(text):
            pieces.append((text[pos:], False))
        for piece, thai in pieces:
            run = p.add_run(piece)
            font = run.font
            font.name = "Tahoma" if thai else "Times New Roman"
            fonts = run._r.get_or_add_rPr().get_or_add_rFonts()
            for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(attr), font.name)
            font.size = Pt(size)
            run._r.get_or_add_rPr().append(run._r.makeelement(qn("w:szCs"), {qn("w:val"): str(int(font.size.pt * 2))}))
            font.bold = True if (bold or "bold" in marks) else None
            font.italic = True if (italic or "italic" in marks) else None
            font.all_caps = True if caps else None
            if "sub" in marks:
                font.subscript = True
            elif "sup" in marks:
                font.superscript = True

    def blank(self, size=BODY_PT, keep_next=False):
        return self.paragraph([(" ", frozenset())], size=size, keep_next=keep_next)

    def _section_break(self, columns: int):
        """End the current section here; `columns` is the layout of the section that ends."""
        from docx.oxml.ns import qn

        sect = copy.deepcopy(self.final_sect)
        cols = sect.find(qn("w:cols"))
        if columns == 1:
            cols.attrib.pop(qn("w:num"), None)
        else:
            cols.set(qn("w:num"), str(columns))
        p = self.paragraph(size=2)
        p._p.get_or_add_pPr().append(sect)

    # -- blocks --

    def set_header(self, text: str):
        """Replace the running header of the template (the conference name) with `text`.

        `^th^` makes a superscript; the first run of the template keeps its font for all of it.
        """
        paragraph = self.doc.sections[0].header.paragraphs[0]
        prototype = copy.deepcopy(paragraph.runs[0]._r)
        for run in list(paragraph.runs):
            run._r.getparent().remove(run._r)
        for piece, marks in parse_inline(text):
            r = copy.deepcopy(prototype)
            paragraph._p.append(r)
            run = paragraph.runs[-1]
            run.text = piece
            run.font.superscript = True if "sup" in marks else None

    def title_block(self, meta: dict):
        if meta.get("header"):
            self.set_header(meta["header"])
        # the file's own properties still describe the template
        props = self.doc.core_properties
        props.title = meta["title"]
        props.author = re.sub(r"\^[^^]*\^", "", meta.get("authors", ""))
        props.last_modified_by = ""
        props.keywords = meta.get("keywords", "")
        self.paragraph(meta["title"], align="center", size=14, bold=True, caps=True)
        self.blank()
        self.paragraph(meta["authors"], align="center", size=12)
        self.blank()
        for affiliation in meta["affiliation"]:
            self.paragraph(affiliation, align="center")
        if meta.get("emails"):
            self.paragraph(meta["emails"], align="center")
        if meta.get("note"):
            self.paragraph(meta["note"], align="center", size=SMALL_PT + 1)
        self.blank()
        self.in_title = False

    def heading(self, text: str):
        if text.lower() == "abstract":
            self.paragraph("ABSTRACT", align="center", italic=True, keep_next=True)
            self.blank(keep_next=True)
            self.first_paragraph = True
            self.in_abstract = True
            return
        self.in_abstract = False
        self.blank(keep_next=True)
        if text.lower() in UNNUMBERED:
            label = text
        else:
            label = f"{ROMAN[self.n_heading]}. {text}"
            self.n_heading += 1
        self.n_sub = 0
        self.paragraph(label, align="center", bold=True, caps=True, keep_next=True)
        self.blank(keep_next=True)
        self.first_paragraph = True

    def subheading(self, text: str):
        if not self.first_paragraph:
            self.blank(keep_next=True)
        label = f"{chr(ord('A') + self.n_sub)}. {text}"
        self.n_sub += 1
        self.paragraph(label, align="left", bold=True, italic=True, keep_next=True)
        self.first_paragraph = True

    def text(self, text: str):
        if self.in_abstract and text.lower().startswith("keywords"):
            self.blank()
            self.paragraph(text, bold=True, italic=True)
            return
        self.paragraph(text, indent=not self.first_paragraph)
        self.first_paragraph = False

    def item(self, text: str):
        self.paragraph("• " + text, left_mm=4.5, hanging_mm=3.0)
        self.first_paragraph = False

    def equation(self, text: str):
        from docx.enum.text import WD_TAB_ALIGNMENT
        from docx.shared import Mm

        self.n_equation += 1
        self.blank()
        p = self.paragraph(align="left")
        stops = p.paragraph_format.tab_stops
        stops.add_tab_stop(Mm(COLUMN_MM / 2), WD_TAB_ALIGNMENT.CENTER)
        stops.add_tab_stop(Mm(COLUMN_MM), WD_TAB_ALIGNMENT.RIGHT)
        self.add_runs(p, "\t")
        for piece, marks in parse_inline(text):
            self.add_runs(p, piece, marks)
        self.add_runs(p, f"\t({self.n_equation})")
        self.blank()
        self.first_paragraph = True  # the text goes on without an indent

    def _span(self, options: dict, draw):
        """Draw a figure or a table, across both columns when it has the `full` option."""
        full = bool(options.get("full"))
        if full:
            self._section_break(2)
        self.blank(size=SMALL_PT)
        draw(FULL_MM if full else COLUMN_MM)
        self.blank(size=SMALL_PT)
        if full:
            self._section_break(1)

    def figure(self, caption: str, path: str, options: dict):
        from docx.shared import Mm

        self.n_figure += 1
        number = self.n_figure

        def draw(max_mm):
            width = min(float(options.get("width", max_mm)), max_mm)
            p = self.paragraph(align="center", keep_next=True)
            p.add_run().add_picture(str(self.figure_dir / path), width=Mm(width))
            self.paragraph(f"Figure {number}. {caption}", align="center", size=SMALL_PT)

        self._span(options, draw)

    def table(self, caption: str, rows: list[list[str]], options: dict):
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.oxml.ns import qn
        from docx.shared import Mm

        self.n_table += 1
        number = self.n_table
        size = float(options.get("size", SMALL_PT))

        def draw(max_mm):
            self.paragraph(f"Table {number}. {caption}", align="left", size=SMALL_PT, keep_next=True)
            n_cols = len(rows[0])
            table = self.doc.add_table(rows=len(rows), cols=n_cols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False
            tbl_pr = table._tbl.tblPr
            borders = tbl_pr.makeelement(qn("w:tblBorders"), {})
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                borders.append(borders.makeelement(qn(f"w:{edge}"), {qn("w:val"): "single", qn("w:sz"): "4",
                                                                      qn("w:space"): "0", qn("w:color"): "auto"}))  # fmt: skip
            tbl_pr.append(borders)
            margins = tbl_pr.makeelement(qn("w:tblCellMar"), {})
            for edge in ("left", "right"):
                margins.append(margins.makeelement(qn(f"w:{edge}"), {qn("w:w"): "40", qn("w:type"): "dxa"}))
            tbl_pr.append(margins)

            # Column widths in proportion to the longest cell, the first column a little wider.
            plain = [[re.sub(r"[*~^\\]", "", c) for c in row] for row in rows]
            longest = [max(len(row[c]) for row in plain) + 2 for c in range(n_cols)]
            if "widths" in options:
                longest = [float(v) for v in str(options["widths"]).split(",")]
            total = sum(longest)
            widths = [max_mm * v / total for v in longest]
            # Fixed layout with the width on the table, the grid and every cell, so Word and
            # LibreOffice agree on it.
            for old in tbl_pr.findall(qn("w:tblW")) + tbl_pr.findall(qn("w:tblLayout")):
                tbl_pr.remove(old)
            tbl_pr.append(tbl_pr.makeelement(qn("w:tblW"), {qn("w:w"): str(int(Mm(max_mm).twips)), qn("w:type"): "dxa"}))
            tbl_pr.append(tbl_pr.makeelement(qn("w:tblLayout"), {qn("w:type"): "fixed"}))
            order = ("tblStyle", "tblW", "jc", "tblInd", "tblBorders", "tblLayout", "tblCellMar", "tblLook")
            rank = {qn(f"w:{name}"): i for i, name in enumerate(order)}  # the order the file format asks for
            for child in sorted(tbl_pr, key=lambda e: rank.get(e.tag, len(rank))):
                tbl_pr.append(child)
            for column, width in zip(table.columns, widths):
                column.width = Mm(width)
            for r, row in enumerate(rows):
                for c, text in enumerate(row):
                    cell = table.cell(r, c)
                    cell.width = Mm(widths[c])
                    p = cell.paragraphs[0]
                    fmt = p.paragraph_format
                    fmt.alignment = 0 if c == 0 else 1  # left, then centred
                    fmt.space_before = fmt.space_after = 0
                    fmt.keep_with_next = r < len(rows) - 1  # keep the rows of a table on one page
                    for piece, marks in parse_inline(text):
                        self.add_runs(p, piece, marks, size=size, bold=(r == 0))

        self._span(options, draw)

    def reference(self, text: str):
        # a web address cannot be broken, and justifying its line leaves wide gaps
        align = "left" if "http" in text else "both"
        self.paragraph(text, align=align, left_mm=5.0, hanging_mm=5.0, size=BODY_PT - 1)

    def write(self, meta: dict, blocks: list[dict]):
        self.title_block(meta)
        for block in blocks:
            kind = block["type"]
            if kind == "heading":
                self.heading(block["text"])
            elif kind == "subheading":
                self.subheading(block["text"])
            elif kind == "paragraph":
                self.text(block["text"])
            elif kind == "item":
                self.item(block["text"])
            elif kind == "equation":
                self.equation(block["text"])
            elif kind == "figure":
                self.figure(block["caption"], block["path"], block["options"])
            elif kind == "table":
                self.table(block["caption"], block["rows"], block["options"])
            elif kind == "reference":
                self.reference(block["text"])

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))


def build(source: Path, template: Path, out: Path) -> dict:
    meta, blocks = parse_paper(source.read_text(encoding="utf-8"))
    if "keywords" in meta:
        # the keywords line closes the abstract
        at = next((i for i, b in enumerate(blocks) if b["type"] == "heading" and b["text"].lower() != "abstract"), len(blocks))
        blocks.insert(at, {"type": "paragraph", "text": f"Keywords – {meta['keywords']}"})
    writer = PaperWriter(template, source.parent)
    writer.write(meta, blocks)
    writer.save(out)
    text = " ".join(b.get("text", "") for b in blocks if b["type"] in ("paragraph", "item"))
    abstract = next((blocks[i + 1]["text"] for i, b in enumerate(blocks)
                     if b["type"] == "heading" and b["text"].lower() == "abstract"), "")  # fmt: skip
    return {"words": len(text.split()), "abstract_words": len(abstract.split()), "figures": writer.n_figure,
            "tables": writer.n_table, "references": sum(b["type"] == "reference" for b in blocks)}  # fmt: skip


def to_pdf(docx_path: Path) -> tuple[Path, int] | None:
    """Convert with LibreOffice; returns the PDF path and its page count, or None without LibreOffice."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        return None
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(docx_path.parent), str(docx_path)],
                   check=True, capture_output=True)  # fmt: skip
    pdf = docx_path.with_suffix(".pdf")
    pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf.read_bytes()))
    return pdf, pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=PAPER_DIR / "paper.md")
    parser.add_argument("--template", type=Path, default=PAPER_DIR / "template_oral_english.docx")
    parser.add_argument("--out", type=Path, default=PAPER_DIR / "thai-flyvec-paper.docx")
    parser.add_argument("--pdf", action="store_true", help="also convert to PDF with LibreOffice and count pages")
    args = parser.parse_args()

    stats = build(args.source, args.template, args.out)
    print(f"wrote {args.out}: {stats['words']:,} words of text, abstract {stats['abstract_words']} words, "
          f"{stats['figures']} figures, {stats['tables']} tables, {stats['references']} references")  # fmt: skip
    if args.pdf:
        result = to_pdf(args.out)
        if result is None:
            sys.exit("LibreOffice (soffice) is not installed, cannot make the PDF")
        print(f"wrote {result[0]}: {result[1]} pages")


if __name__ == "__main__":
    main()
