"""Small python-docx toolkit: the styling layer for the handbook.

Kept separate from the content so the document can be re-styled without touching a
single sentence: colours, spacing, code blocks, tables, callouts, headers/footers,
page numbers and a TOC field all live here.
"""

from __future__ import annotations

import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import content as C

BODY_FONT = "Calibri"
MONO_FONT = "Consolas"


def _shade(element, fill: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    element.append(shd)


def _border(paragraph, *, bottom=None, top=None, left=None, size=6, color=None) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    for edge, on in (("top", top), ("bottom", bottom), ("left", left)):
        if not on:
            continue
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "6")
        el.set(qn("w:color"), color or C.LINE)
        borders.append(el)
    pPr.append(borders)


_INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_markup(paragraph, value: str, *, size: float, color: str, bold: bool = False,
               italic: bool = False) -> None:
    """Write `value` into a docx paragraph, rendering `code` in mono and **bold** in bold.

    Word has no markdown, so without this the backticks in the content would print
    literally. Code runs keep the surrounding colour and shrink slightly.
    """
    for chunk in _INLINE_RE.split(str(value)):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            run.font.size = Pt(size)
            run.font.bold = True
            run.font.name = BODY_FONT
            run.font.color.rgb = RGBColor.from_string(color)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            run.font.size = Pt(max(size - 0.6, 7.5))
            run.font.bold = bold
            run.font.name = MONO_FONT
            run.font.color.rgb = RGBColor.from_string("1F2A37")
        else:
            run = paragraph.add_run(chunk)
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.italic = italic
            run.font.name = BODY_FONT
            run.font.color.rgb = RGBColor.from_string(color)


def _field(paragraph, instr: str, placeholder: str = "") -> None:
    run = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    run._r.append(fld)
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    run._r.append(instr_el)
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run._r.append(sep)
    if placeholder:
        paragraph.add_run(placeholder)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)


class Handbook:
    def __init__(self) -> None:
        self.doc = Document()
        self._setup_styles()
        self._setup_page()

    # ------------------------------------------------------------------ setup
    def _setup_page(self) -> None:
        for section in self.doc.sections:
            section.page_width = Cm(21.0)
            section.page_height = Cm(29.7)
            section.left_margin = Cm(2.3)
            section.right_margin = Cm(2.3)
            section.top_margin = Cm(2.0)
            section.bottom_margin = Cm(1.9)
            section.header_distance = Cm(1.0)
            section.footer_distance = Cm(0.9)

    def _setup_styles(self) -> None:
        normal = self.doc.styles["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = Pt(10.5)
        normal.font.color.rgb = RGBColor.from_string(C.INK)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.22
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

        for name, size, color, before, after in (
            ("Heading 1", 19, C.INK, 20, 8),
            ("Heading 2", 13.5, C.GREEN_DARK, 14, 5),
            ("Heading 3", 11.5, C.INK, 10, 4),
        ):
            style = self.doc.styles[name]
            style.font.name = BODY_FONT
            style.font.size = Pt(size)
            style.font.bold = True
            style.font.color.rgb = RGBColor.from_string(color)
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(after)
            style.paragraph_format.keep_with_next = True

    # ---------------------------------------------------------------- blocks
    def cover(self, title: str, subtitle: str, kicker: str, meta: list[str]) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Cm(16.4)
        tcPr = cell._tc.get_or_add_tcPr()
        _shade(tcPr, C.INK)
        mar = OxmlElement("w:tcMar")
        for edge, width_cm in (("top", 0.0), ("left", 0.55), ("bottom", 0.0), ("right", 0.55)):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:w"), str(int(width_cm * 567)))
            el.set(qn("w:type"), "dxa")
            mar.append(el)
        tcPr.append(mar)
        cell.vertical_alignment = 1

        def line(text_value: str, size: int, color: str, *, bold=False, space_before=0, italic=False):
            p = cell.paragraphs[0] if not cell.paragraphs[0].runs and space_before == 0 else cell.add_paragraph()
            p.paragraph_format.space_before = Pt(space_before)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(text_value)
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.italic = italic
            run.font.name = BODY_FONT
            run.font.color.rgb = RGBColor.from_string(color)
            return p

        line("", 10, C.INK, space_before=26)
        line(kicker.upper(), 9.5, C.GREEN, bold=True, space_before=10)
        line(title, 30, "FFFFFF", bold=True, space_before=8)
        line(subtitle, 13, "C3CDDA", space_before=10)
        line("", 9, C.INK, space_before=12)
        for item in meta:
            line(item, 9.5, "8E9BAE", space_before=2)
        line("", 9, C.INK, space_before=18)
        self.doc.add_paragraph()

    def h1(self, text_value: str, number: str | None = None) -> None:
        if number:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(number)
            run.font.size = Pt(10)
            run.font.bold = True
            run.font.color.rgb = RGBColor.from_string(C.GREEN)
        p = self.doc.add_heading(text_value, level=1)
        _border(p, bottom=True, size=8, color=C.GREEN)

    def h2(self, text_value: str) -> None:
        self.doc.add_heading(text_value, level=2)

    def h3(self, text_value: str) -> None:
        self.doc.add_heading(text_value, level=3)

    def p(self, text_value: str, *, italic=False, size=10.5, color=C.INK, space_after=6,
          align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
        para = self.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(space_after)
        para.alignment = align
        add_markup(para, text_value, size=size, color=color, italic=italic)

    def lead(self, text_value: str) -> None:
        """Opening paragraph of a chapter: bigger, grey, spaced."""
        self.p(text_value, size=11.5, color=C.SLATE, space_after=10)

    def bullets(self, items: list[str], *, style: str = "List Bullet") -> None:
        for item in items:
            para = self.doc.add_paragraph(style=style)
            para.paragraph_format.space_after = Pt(3)
            para.paragraph_format.line_spacing = 1.18
            if ":" in item:
                lead, tail = item.split(":", 1)
                add_markup(para, f"{lead}:", size=10.5, color=C.INK, bold=True)
                add_markup(para, tail, size=10.5, color=C.INK)
            else:
                add_markup(para, item, size=10.5, color=C.INK)

    def numbers(self, items: list[str]) -> None:
        self.bullets(items, style="List Number")

    def code(self, lines: list[str], *, caption: str = "") -> None:
        if caption:
            cap = self.doc.add_paragraph()
            cap.paragraph_format.space_before = Pt(6)
            cap.paragraph_format.space_after = Pt(2)
            run = cap.add_run(caption)
            run.font.size = Pt(8.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor.from_string(C.SLATE)
        for i, line in enumerate(lines):
            para = self.doc.add_paragraph()
            pf = para.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.left_indent = Cm(0.3)
            pf.line_spacing = 1.02
            _shade(para._p.get_or_add_pPr(), "F4F6F8")
            run = para.add_run(line if line else " ")
            run.font.name = MONO_FONT
            run.font.size = Pt(8.8)
            run.font.color.rgb = RGBColor.from_string("1F2A37" if not line.startswith("#") else C.SLATE)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def callout(self, title: str, body: str, *, color=C.GREEN, fill="EAF7F1") -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Cm(16.4)
        _shade(cell._tc.get_or_add_tcPr(), fill)
        para = cell.paragraphs[0]
        para.paragraph_format.space_before = Pt(4)
        run = para.add_run(title.upper())
        run.font.size = Pt(8.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor.from_string(color)
        para2 = cell.add_paragraph()
        para2.paragraph_format.space_after = Pt(4)
        add_markup(para2, body, size=10, color=C.INK)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def table(self, headers: list[str], rows: list[list[str]], *, widths: list[float] | None = None,
              size=9.0) -> None:
        tbl = self.doc.add_table(rows=1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
        tbl.autofit = True
        hdr = tbl.rows[0].cells
        for i, header in enumerate(headers):
            hdr[i].text = ""
            para = hdr[i].paragraphs[0]
            para.paragraph_format.space_after = Pt(2)
            run = para.add_run(header.upper())
            run.font.size = Pt(8)
            run.font.bold = True
            run.font.color.rgb = RGBColor.from_string(C.SLATE)
            _shade(hdr[i]._tc.get_or_add_tcPr(), C.MIST)

        for row in rows:
            cells = tbl.add_row().cells
            for i, value in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                para.paragraph_format.space_after = Pt(2)
                add_markup(para, str(value), size=size, color=C.INK, bold=i == 0)
        if widths:
            for row in tbl.rows:
                for i, width in enumerate(widths):
                    row.cells[i].width = Cm(width)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def page_break(self) -> None:
        self.doc.add_page_break()

    def toc(self) -> None:
        p = self.doc.add_paragraph()
        _field(p, 'TOC \\o "1-2" \\h \\z \\u', "Right-click → Update Field to build the contents.")
        self.p("(In Word: References → Update Table. In LibreOffice: Tools → Update → Indexes.)",
               size=8.5, color=C.SLATE, italic=True)

    def header_footer(self, title: str) -> None:
        section = self.doc.sections[0]
        section.different_first_page_header_footer = True
        hp = section.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = hp.add_run(title)
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string("9AA6B2")

        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run("Chatterbox → Sheng  ·  Msingi-style TTS handbook  ·  page ")
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string("9AA6B2")
        _field(fp, "PAGE", "1")
        run2 = fp.add_run(" of ")
        run2.font.size = Pt(8)
        run2.font.color.rgb = RGBColor.from_string("9AA6B2")
        _field(fp, "NUMPAGES", "1")

    def save(self, path: str) -> None:
        self.doc.save(path)
