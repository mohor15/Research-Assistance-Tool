"""Newsletter PDF download (Section 3): a pure, in-memory transform of the
ALREADY-GENERATED newsletter Markdown (`ui.dashboard_data.
render_newsletter_markdown`) into a PDF -- never a second, independent
data-gathering pass over events/reports, and never an LLM call. This keeps
"Preserve Markdown generation" literal: the Markdown string remains the
single source of truth for newsletter content; this module only renders
that exact same text differently.

No side effects at all: `render_newsletter_pdf` reads nothing from the
database and writes nothing to it. A failure here can therefore never lose
a selection or alter a persisted report -- there is nothing for it to
alter.

The layout deliberately mirrors the in-app newsletter preview (navy
masthead with a crimson rule, serif body, numbered story headings, small
uppercase labels, a green key-points box), so the downloaded file looks like
what the user reviewed on screen. The leading `# ...` title line of the
Markdown is replaced by the masthead (the Markdown itself is unchanged).

Supports the limited Markdown subset `render_newsletter_markdown`/
`_render_tier_b_markdown` actually produce: `#`/`##`/`###` headers,
`**bold**`, `_italic_`, `[text](url)` links, `- ` bullets, and `> `
blockquotes (used for Tier B's "Key points from the article" box) --
never a general-purpose Markdown parser.
"""

from __future__ import annotations

import html
import io
import re
from datetime import date
from typing import List, Optional

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, NextPageTemplate, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\w)_(.+?)_(?!\w)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_LABEL_RE = re.compile(r"^\*\*([^*]+)\*\*$")
_NOTE_RE = re.compile(r"^_(.+)_$")
_STORY_RE = re.compile(r"^(\d+)\.\s+(.*)$")

NAVY = HexColor("#0f1b36")
NAVY_2 = HexColor("#1f3466")
CRIMSON = HexColor("#d4143c")
INK = HexColor("#2b3445")
MUTED = HexColor("#667085")
LINE = HexColor("#e4e7ec")
GREEN = HexColor("#17b26a")
GREEN_BG = HexColor("#ecfdf3")
_LINK_COLOR_HEX = "#2449c9"
_NAVY_HEX = "#0f1b36"


def _inline_to_reportlab_markup(text: str) -> str:
    """Escapes raw text first (so stray `<`/`&` in article titles can never
    be interpreted as markup), then converts the small inline-Markdown
    subset above into ReportLab's own mini-markup tags."""
    escaped = html.escape(text, quote=False)
    escaped = _BOLD_RE.sub(rf'<font color="{_NAVY_HEX}"><b>\1</b></font>', escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    escaped = _LINK_RE.sub(rf'<link href="\2"><u><font color="{_LINK_COLOR_HEX}">\1</font></u></link>', escaped)
    return escaped


_JA_SERIF = "HeiseiMin-W3"
_JA_SANS = "HeiseiKakuGo-W5"


def _fonts(japanese: bool) -> dict:
    if japanese:
        # Built-in Adobe CID fonts: render Japanese without bundling a TTF.
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        for name in (_JA_SERIF, _JA_SANS):
            pdfmetrics.registerFont(UnicodeCIDFont(name))
            pdfmetrics.registerFontFamily(name, normal=name, bold=name, italic=name, boldItalic=name)
        return {"serif": _JA_SERIF, "serif_bold": _JA_SERIF, "serif_italic": _JA_SERIF, "sans": _JA_SANS, "sans_bold": _JA_SANS}
    return {"serif": "Times-Roman", "serif_bold": "Times-Bold", "serif_italic": "Times-Italic", "sans": "Helvetica", "sans_bold": "Helvetica-Bold"}


def _build_styles(japanese: bool = False) -> dict:
    f = _fonts(japanese)
    base = dict(fontName=f["serif"], fontSize=10.5, leading=15.5, textColor=INK)
    return {
        "body": ParagraphStyle("NewsletterBody", spaceAfter=5, **base),
        "h2": ParagraphStyle("NewsletterH2", fontName=f["serif_bold"], fontSize=16, leading=20, textColor=NAVY, spaceBefore=4, spaceAfter=4),
        "story": ParagraphStyle("NewsletterStory", fontName=f["serif_bold"], fontSize=13.5, leading=18, textColor=NAVY,
                                spaceBefore=6, spaceAfter=5, keepWithNext=1, leftIndent=26, bulletIndent=0,
                                bulletFontName=f["sans_bold"], bulletFontSize=12, bulletColor=CRIMSON),
        "story_plain": ParagraphStyle("NewsletterStoryPlain", fontName=f["serif_bold"], fontSize=13.5, leading=18, textColor=NAVY,
                                      spaceBefore=6, spaceAfter=5, keepWithNext=1),
        "h4": ParagraphStyle("NewsletterH4", fontName=f["serif_bold"], fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=8, spaceAfter=3, keepWithNext=1),
        "label": ParagraphStyle("NewsletterLabel", fontName=f["sans_bold"], fontSize=7.5, leading=10, textColor=MUTED,
                                spaceBefore=7, spaceAfter=1.5, keepWithNext=1),
        "note": ParagraphStyle("NewsletterNote", parent=None, fontName=f["serif_italic"], fontSize=9.5, leading=14, textColor=MUTED, spaceAfter=5),
        "bullet": ParagraphStyle("NewsletterBullet", leftIndent=14, bulletIndent=2, spaceAfter=2.5, **base),
        "quote_body": ParagraphStyle("NewsletterQuote", spaceAfter=2, **{**base, "fontSize": 10, "leading": 14.5}),
        "quote_bullet": ParagraphStyle("NewsletterQuoteBullet", leftIndent=13, bulletIndent=1, spaceAfter=2, **{**base, "fontSize": 10, "leading": 14.5}),
        "fonts": f,
    }


def _label_text(text: str, japanese: bool) -> str:
    plain = html.escape(text, quote=False)
    return plain if japanese else plain.upper()


def _bullet(text: str, styles: dict, quote: bool = False) -> Paragraph:
    style = styles["quote_bullet" if quote else "bullet"]
    return Paragraph(_inline_to_reportlab_markup(text), style, bulletText="•")


def _issue_date(japanese: bool, today: Optional[date] = None) -> str:
    d = today or date.today()
    return f"{d.year}年{d.month}月{d.day}日" if japanese else f"{d.strftime('%B')} {d.day}, {d.year}"


def render_newsletter_pdf(markdown_text: str, japanese: bool = False) -> bytes:
    """Converts `markdown_text` (as produced by `render_newsletter_markdown`)
    into a PDF styled like the in-app preview, returned as raw bytes. Pure
    function, no I/O beyond the in-memory buffer."""
    styles = _build_styles(japanese)
    fonts = styles["fonts"]
    story: List = [NextPageTemplate("later")]
    paragraph_buffer: List[str] = []
    quote_lines: List[str] = []
    stories_seen = 0
    skipped_title = False

    def flush_paragraph() -> None:
        if not paragraph_buffer:
            return
        lines = list(paragraph_buffer)
        paragraph_buffer.clear()
        label = _LABEL_RE.match(lines[0])
        if label:
            story.append(Paragraph(_label_text(label.group(1), japanese), styles["label"]))
            lines = lines[1:]
        if not lines:
            return
        joined = " ".join(lines) if len(lines) == 1 else "<br/>".join(_inline_to_reportlab_markup(x) for x in lines)
        note = _NOTE_RE.match(lines[0]) if len(lines) == 1 else None
        if note:
            story.append(Paragraph(html.escape(note.group(1), quote=False), styles["note"]))
        elif len(lines) == 1:
            story.append(Paragraph(_inline_to_reportlab_markup(lines[0]), styles["body"]))
        else:
            story.append(Paragraph(joined, styles["body"]))

    def flush_quote() -> None:
        if not quote_lines:
            return
        cell: List = []
        for line in quote_lines:
            line = line.strip()
            label = _LABEL_RE.match(line)
            if label:
                cell.append(Paragraph(_label_text(label.group(1), japanese), ParagraphStyle("QL", parent=styles["label"], spaceBefore=0)))
            elif line.startswith("- "):
                cell.append(_bullet(line[2:], styles, quote=True))
            else:
                cell.append(Paragraph(_inline_to_reportlab_markup(line), styles["quote_body"]))
        quote_lines.clear()
        box = Table([[cell]], colWidths=["100%"])
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), GREEN_BG),
            ("LINEBEFORE", (0, 0), (0, -1), 3, GREEN),
            ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(Spacer(1, 3))
        story.append(box)
        story.append(Spacer(1, 6))

    def flush_all() -> None:
        flush_paragraph()
        flush_quote()

    for raw_line in markdown_text.split("\n"):
        stripped = raw_line.strip()
        if stripped.startswith(">"):
            flush_paragraph()
            quote_lines.append(stripped[1:].strip())
            continue
        flush_quote()
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("### "):
            flush_all()
            title = stripped[4:]
            m = _STORY_RE.match(title)
            if m:
                stories_seen += 1
                if stories_seen > 1:
                    story.append(Spacer(1, 4))
                    story.append(HRFlowable(width="100%", thickness=0.6, color=LINE, spaceBefore=2, spaceAfter=6))
                story.append(Paragraph(_inline_to_reportlab_markup(m.group(2)), styles["story"], bulletText=f"{int(m.group(1)):02d}"))
            else:
                story.append(Paragraph(_inline_to_reportlab_markup(title), styles["story_plain"]))
        elif stripped.startswith("## "):
            flush_all()
            story.append(Paragraph(_inline_to_reportlab_markup(stripped[3:]), styles["h2"]))
            story.append(HRFlowable(width=34, thickness=2, color=CRIMSON, hAlign="LEFT", spaceBefore=1, spaceAfter=8))
        elif stripped.startswith("# "):
            flush_all()
            if not skipped_title:
                skipped_title = True  # replaced by the masthead
            else:
                story.append(Paragraph(_inline_to_reportlab_markup(stripped[2:]), styles["h2"]))
        elif stripped.startswith("- "):
            flush_paragraph()
            story.append(_bullet(stripped[2:], styles))
        else:
            paragraph_buffer.append(stripped)
    flush_all()

    width, height = letter
    margin, band = 54, 96
    brand = "エージェンティックAI" if japanese else "AGENTIC AI"
    subtitle = "リサーチツール" if japanese else "Research Tool"
    footer_name = "エージェンティックAIリサーチツール" if japanese else "Agentic AI Research Tool"
    issue = _issue_date(japanese)

    def footer(canvas, doc) -> None:
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.6)
        canvas.line(margin, 40, width - margin, 40)
        canvas.setFont(fonts["sans"], 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin, 28, footer_name)
        canvas.drawRightString(width - margin, 28, str(doc.page))

    def first_page(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, height - band, width, band, fill=1, stroke=0)
        canvas.setFillColor(NAVY_2)  # subtle lower tint, echoing the preview gradient
        canvas.rect(0, height - band, width, band * 0.45, fill=1, stroke=0)
        canvas.setFillColor(CRIMSON)
        canvas.rect(0, height - band - 3, width, 3, fill=1, stroke=0)
        space = 5 if not japanese else 2.5
        size = 18
        text_w = stringWidth(brand, fonts["sans_bold"], size) + space * (len(brand) - 1)
        canvas.saveState()  # keep the letter-spacing from leaking into later text
        t = canvas.beginText((width - text_w) / 2, height - 40)
        t.setFont(fonts["sans_bold"], size)
        t.setCharSpace(space)
        t.setFillColor(white)
        t.textOut(brand)
        canvas.drawText(t)
        canvas.restoreState()
        canvas.setFont(fonts["serif"], 11.5)
        canvas.setFillColor(HexColor("#dbe4ff"))
        canvas.drawCentredString(width / 2, height - 60, subtitle)
        canvas.setFont(fonts["sans"], 8)
        canvas.setFillColor(HexColor("#8fa0c4"))
        canvas.drawCentredString(width / 2, height - 78, issue)
        canvas.restoreState()
        footer(canvas, doc)

    buffer = io.BytesIO()
    doc = BaseDocTemplate(
        buffer, pagesize=letter, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=54,
        title="Agentic AI Research Tool Newsletter", author="Agentic AI Research Tool",
    )
    inner_w = width - 2 * margin
    doc.addPageTemplates([
        PageTemplate(id="first", onPage=first_page, frames=[Frame(margin, 54, inner_w, height - band - 3 - 54 - 22, id="f1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)]),
        PageTemplate(id="later", onPage=footer, frames=[Frame(margin, 54, inner_w, height - 54 - 54, id="f2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)]),
    ])
    doc.build(story)
    return buffer.getvalue()
