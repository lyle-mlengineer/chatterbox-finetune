"""Build the presentation: slides/chatterbox-sheng-deck.pptx (then PDF via LibreOffice).

    python slides/build_deck.py

Design notes
------------
* 16:9, 13.33 x 7.5 in, hand-placed geometry - no bullet-point think, every slide has
  one idea, one headline and a footer with the page number.
* Palette and copy live in `content.py` so the handbook says exactly the same things.
* Tables and diagrams are drawn from rectangles and connectors rather than pptx table
  objects: full control over colour, hairlines and spacing, and LibreOffice renders the
  PDF without shifting cell borders.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content as C  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "chatterbox-sheng-deck.pptx"

W, H = 13.333, 7.5
M = 0.72                 # page margin
CW = W - 2 * M           # content width


# --------------------------------------------------------------------- helpers
def rgb(hex_str: str) -> RGBColor:
    return RGBColor.from_string(hex_str)


def _no_line(shape) -> None:
    shape.line.fill.background()


def rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.shadow.inherit = False
    if fill:
        sp.fill.solid()
        sp.fill.fore_color.rgb = rgb(fill)
    else:
        sp.fill.background()
    if line:
        sp.line.color.rgb = rgb(line)
        sp.line.width = Pt(line_w)
    else:
        _no_line(sp)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sp.adjustments[0] = radius
        except (IndexError, ValueError):
            pass
    sp.text_frame.word_wrap = True
    return sp


def textbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP, margins=(0, 0, 0, 0)):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = (Inches(m) for m in margins)
    return tb


def style_run(run, *, size, color, bold=False, font=None, italic=False, spacing=None):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font or C.FONT
    f.color.rgb = rgb(color)
    if spacing is not None:  # letter-spacing, in hundredths of a point
        run.font._rPr.set("spc", str(int(spacing * 100)))
    return run


_INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def inline_runs(value: str, *, size: float, color: str, bold: bool = False, font: str | None = None,
                spacing: float | None = None) -> list[tuple[str, dict]]:
    """Split text into runs, rendering `code` in mono and **bold** in bold.

    Slides have no markdown, so the backticks would otherwise print literally.
    """
    pieces: list[tuple[str, dict]] = []
    for chunk in _INLINE_RE.split(str(value)):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            pieces.append((chunk[2:-2], {"size": size, "color": color, "bold": True, "font": font,
                                         "spacing": spacing}))
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            pieces.append((chunk[1:-1], {"size": max(size - 0.7, 8), "color": color, "bold": bold,
                                         "font": "Consolas", "spacing": spacing}))
        else:
            pieces.append((chunk, {"size": size, "color": color, "bold": bold, "font": font,
                                   "spacing": spacing}))
    return pieces


def para(tf, first=False, *, space_before=0, space_after=0, line_spacing=1.0, align=PP_ALIGN.LEFT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    p.alignment = align
    return p


def text(slide, x, y, w, h, body, *, size=15, color=C.INK, bold=False, font=None,
         align=PP_ALIGN.LEFT, line_spacing=1.15, anchor=MSO_ANCHOR.TOP, spacing=None,
         italic=False):
    """Single-block text; `body` may be a string or a list of (str, kwargs) runs."""
    tb = textbox(slide, x, y, w, h, anchor=anchor)
    p = para(tb.text_frame, True, line_spacing=line_spacing, align=align)
    for chunk in body if isinstance(body, list) else [(body, {})]:
        piece, extra = chunk if isinstance(chunk, tuple) else (chunk, {})
        for run_text, style in inline_runs(
            piece,
            size=extra.get("size", size),
            color=extra.get("color", color),
            bold=extra.get("bold", bold),
            font=extra.get("font", font),
            spacing=extra.get("spacing", spacing),
        ):
            style_run(p.add_run(), italic=extra.get("italic", italic), **style).text = run_text
    return tb


def bullets(slide, x, y, w, h, items, *, size=15, gap=9, marker="—", marker_color=C.GREEN,
            color=C.INK, line_spacing=1.1, bold_lead=True):
    """Bullet list where the part before ':' is bold - one idea per line."""
    tb = textbox(slide, x, y, w, h)
    tf = tb.text_frame
    for i, item in enumerate(items):
        lead, tail = (item.split(":", 1) + [""])[:2] if ":" in item else ("", item)
        p = para(tf, i == 0, space_after=gap, line_spacing=line_spacing)
        style_run(p.add_run(), size=size, color=marker_color, bold=True).text = f"{marker}  "
        if lead and bold_lead:
            for run_text, style in inline_runs(lead + ":", size=size, color=color, bold=True):
                style_run(p.add_run(), **style).text = run_text
            if tail:
                for run_text, style in inline_runs(tail, size=size, color=color):
                    style_run(p.add_run(), **style).text = run_text
        else:
            for run_text, style in inline_runs(item, size=size, color=color):
                style_run(p.add_run(), **style).text = run_text
    return tb


def connector(slide, x1, y1, x2, y2, *, color=C.LINE, width=1.25, dash=False, arrow=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(_tag("a:prstDash", val="dash"))
    if arrow:
        ln.append(_tag("a:tailEnd", type="triangle", w="med", len="med"))
    return c


def _tag(name, **attrs):
    from pptx.oxml.ns import qn
    from lxml import etree

    el = etree.SubElement(etree.Element("dummy"), qn(name))
    for key, value in attrs.items():
        el.set(key, str(value))
    return el


# ------------------------------------------------------------------- the deck
class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.page = 0

    # ---------------------------------------------------------------- frames
    def new(self, bg: str = C.PAPER):
        slide = self.prs.slides.add_slide(self.blank)
        if bg != C.PAPER:
            rect(slide, 0, 0, W, H, fill=bg)
        self.page += 1
        return slide

    def chrome(self, slide, kicker: str, title: str, *, accent=C.GREEN, rule=True) -> None:
        text(slide, M, 0.42, CW, 0.28, kicker.upper(), size=10.5, color=accent, bold=True, spacing=1.4)
        text(slide, M, 0.72, CW, 0.9, title, size=30, color=C.INK, bold=True, line_spacing=0.98)
        if rule:
            rect(slide, M, 1.62, CW, 0.014, fill=C.LINE)
        self.footer(slide)

    def footer(self, slide, *, dark=False) -> None:
        color = "7A8798" if not dark else "6B7A8F"
        text(slide, M, H - 0.52, CW * 0.7, 0.3,
             "Chatterbox → Sheng   ·   Msingi-style TTS recipe",
             size=9, color=color, spacing=0.4)
        text(slide, W - M - 1.2, H - 0.52, 1.2, 0.3, f"{self.page:02d}",
             size=9, color=color, align=PP_ALIGN.RIGHT, bold=True)

    # -------------------------------------------------------------- layouts
    def cover(self) -> None:
        s = self.new(C.INK)
        # signature wave motif: 24 bars, height follows a soft envelope
        import math

        base_y = 5.55
        for i in range(46):
            t = i / 45
            amp = (0.10 + 0.62 * abs(math.sin(t * math.pi * 1.6)) * (1 - 0.45 * t))
            bar_h = amp * (0.9 + 0.1 * math.sin(i * 1.9))
            rect(s, M + i * 0.265, base_y - bar_h / 2, 0.105, bar_h,
                 fill=C.GREEN if i % 7 else C.AMBER)
        text(s, M, 0.95, CW * 0.8, 0.3, C.KICKER.upper(), size=11, color=C.GREEN, bold=True, spacing=1.8)
        text(s, M, 1.45, CW * 0.92, 2.2, C.TITLE, size=54, color="FFFFFF", bold=True, line_spacing=0.94)
        text(s, M, 3.35, CW * 0.78, 1.1, C.SUBTITLE, size=16.5, color="C3CDDA", line_spacing=1.3)
        rect(s, M, 4.55, 1.9, 0.045, fill=C.GREEN)
        text(s, M, 4.78, CW * 0.7, 0.4, C.BYLINE, size=13, color="8E9BAE")
        text(s, W - M - 3.6, H - 1.05, 3.6, 0.4,
             "Resemble AI Chatterbox  ·  MIT  ·  sw + en",
             size=10.5, color="6B7A8F", align=PP_ALIGN.RIGHT)

    def section(self, number: str, title: str, subtitle: str) -> None:
        s = self.new(C.INK)
        text(s, M, 2.05, 3.0, 1.4, number, size=96, color=C.GREEN_DARK, bold=True, line_spacing=0.9)
        rect(s, M + 0.04, 3.42, 1.5, 0.05, fill=C.GREEN)
        text(s, M + 0.02, 3.72, CW * 0.8, 0.7, title, size=38, color="FFFFFF", bold=True)
        text(s, M + 0.02, 4.62, CW * 0.6, 0.9, subtitle, size=16, color="9BA8BA", line_spacing=1.3)
        self.footer(s, dark=True)

    def statement(self, big: str, small: str, *, note: str = "") -> None:
        """A full-bleed sentence slide: the pause between sections."""
        s = self.new(C.INK)
        text(s, M, 2.35, CW * 0.9, 2.0, big, size=36, color="FFFFFF", bold=True, line_spacing=1.08)
        rect(s, M, 3.15, 0.9, 0.05, fill=C.AMBER)
        text(s, M, 3.5, CW * 0.72, 1.2, small, size=17, color="A9B6C6", line_spacing=1.3)
        if note:
            text(s, M, H - 1.35, CW * 0.8, 0.5, note, size=11, color="6B7A8F")
        self.footer(s, dark=True)

    def facts_strip(self, slide, y: float = 5.72) -> None:
        n = len(C.FACTS)
        col_w = CW / n
        for i, (big, label) in enumerate(C.FACTS):
            x = M + i * col_w
            text(slide, x, y, col_w - 0.15, 0.5, big, size=25, color=C.GREEN, bold=True)
            text(slide, x, y + 0.46, col_w - 0.15, 0.6, label, size=10.5, color=C.SLATE, line_spacing=1.1)

    def table(self, slide, x: float, y: float, widths: list[float], rows: list[list],
              *, size=12.5, header: bool = True, row_h: float | None = None,
              colors: list[str] | None = None, bold_col0: bool = True, pad: float = 0.12):
        """Hand-drawn table: no default borders, hairline rules, generous padding."""
        total_w = sum(widths)
        assert abs(total_w - CW) < 0.9 or total_w <= CW + 0.01, f"table wider than page: {total_w}"
        row_heights = [row_h] * len(rows) if row_h else None
        cy = y
        for r, row in enumerate(rows):
            is_header = header and r == 0
            cells_lines = 1
            cx = x
            row_height = (row_heights[r] if row_heights else 0.0)
            for c, cell in enumerate(row):
                color = C.SLATE if is_header else (colors[c] if colors else C.INK)
                if is_header:
                    color = C.SLATE
                bold = is_header or (bold_col0 and c == 0)
                fs = size - 0.5 if is_header else size
                text(slide, cx + pad, cy + 0.09, widths[c] - 2 * pad, (row_height or 0.36) - 0.1,
                     str(cell), size=fs, color=color, bold=bold, line_spacing=1.05)
                cx += widths[c]
            if not row_heights:
                # estimate height from the longest cell in the row
                est = 1
                for c, cell in enumerate(row):
                    chars = len(str(cell))
                    per_line = max(8, int(widths[c] * 11.2))
                    est = max(est, -(-chars // per_line))
                row_height = 0.28 + est * (size / 62.0) * 1.55
            if is_header:
                rect(slide, x, cy, total_w, 0.02, fill=C.INK)
            rect(slide, x, cy + row_height, total_w, 0.008, fill=C.LINE)
            cy += row_height
        return cy

    def code(self, slide, x: float, y: float, w: float, lines: list[tuple[str, str]],
             *, size=12.5, pad=0.22, title: str = "") -> float:
        """Dark terminal panel. Each line is (text, colour-key)."""
        line_h = size / 52.0 * 1.02
        height = pad * 2 + len(lines) * line_h + (0.28 if title else 0)
        rect(slide, x, y, w, height, fill=C.INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.035)
        for i in range(3):  # window dots
            rect(slide, x + 0.22 + i * 0.16, y + 0.17, 0.075, 0.075, fill="3A4657", shape=MSO_SHAPE.OVAL)
        ty = y + pad + (0.12 if title else 0.06)
        if title:
            text(slide, x + 0.8, y + 0.12, w - 1.0, 0.25, title, size=10, color="6B7A8F", font="Consolas")
        tb = textbox(slide, x + pad, ty, w - 2 * pad, height - pad)
        palette = {"cmd": C.GREEN, "out": "9BA8BA", "comment": "6B7A8F", "key": C.AMBER, "plain": "D7DEE8"}
        for i, (line, kind) in enumerate(lines):
            p = para(tb.text_frame, i == 0, line_spacing=1.12)
            style_run(p.add_run(), size=size, color=palette.get(kind, "D7DEE8"), font="Consolas").text = line or " "
        return height

    def save(self) -> Path:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(OUT)
        return OUT

